"""
Terminal code block formatting with syntax highlighting.

Detects fenced code blocks (```) in streaming output and applies
Pygments syntax highlighting with a dark background for terminal display.
"""

from __future__ import annotations

import re
import shutil
from io import StringIO
from typing import Optional, Tuple

try:
    import regex
    from pygments import highlight
    from pygments.formatters.terminal import TerminalFormatter
    from pygments.lexers import get_lexer_by_name, guess_lexer
    from pygments.util import ClassNotFound

    HAS_PYGMENTS = True
except ImportError:
    HAS_PYGMENTS = False

# Map of recognized language identifiers after ``` delimiter
LANGUAGES = {
    "python": "python",
    "c#": "csharp",
    "csharp": "csharp",
    "c": "c",
    "c++": "c",
    "cpp": "c",
    "java": "java",
    "javascript": "javascript",
    "js": "javascript",
    "rust": "rust",
    "ruby": "ruby",
    "go": "go",
    "php": "php",
    "yaml": "yaml",
    "json": "json",
}


class BlackBackgroundTerminalFormatter(TerminalFormatter):
    """Terminal formatter that adds a black background to code blocks."""

    code_pad: int = 2
    block_pad_left: int = 1

    def __init__(self):
        super().__init__(style="monokai")

    def begin(self):
        self.code_pad = 2
        self.block_pad_left = 1

    def format(self, tokensource, outfile):
        buffer = StringIO()
        super().format(tokensource, buffer)
        content = buffer.getvalue()

        lines = content.split("\n")
        padded_lines = [
            f"{' ' * self.code_pad}{line}{' ' * self.code_pad}" for line in lines
        ][:-1]
        content = "\n".join(padded_lines)

        modified_content = self._add_black_background(content)
        modified_content = "\n".join(
            [modified_content.split("\n")[0]]
            + [
                f"{' ' * self.block_pad_left}{line}"
                for line in modified_content.split("\n")[1:]
            ]
        )
        modified_content += "\n"
        outfile.write(modified_content)

    @staticmethod
    def _add_black_background(content: str) -> str:
        lines = content.split("\n")
        processed_lines = []
        for line in lines:
            tokens = re.split(r"(\033\[[^m]*m)", line)
            processed_tokens = []
            for token in tokens:
                if re.match(r"\033\[[^m]*m", token):
                    processed_tokens.append(f"{token}\033[40m")
                else:
                    processed_tokens.append(f"\033[40m{token}\033[0m")
            processed_line = "".join(processed_tokens)
            processed_line += "\033[0m"
            processed_lines.append(processed_line)
        return "\n".join(processed_lines)


class CodeBlockFormatter:
    """Detects and formats fenced code blocks in streamed text.

    Intercepts streaming output to detect ``` delimiters, buffers code
    block content, and renders it with syntax highlighting using Pygments.

    If Pygments or regex is not installed, code blocks are passed through
    without formatting.
    """

    def __init__(self):
        if not HAS_PYGMENTS:
            self._enabled = False
            return

        self._enabled = True
        delimiter_exp = r"^```[^\s]*"
        self._delimiter_pattern = regex.compile(delimiter_exp)
        self._held_chunk = ""
        self._formatter = BlackBackgroundTerminalFormatter()
        self._lines = []
        self._formatted_lines = []
        self._code_block_text = ""
        self._lines_printed = 0
        self._last_lexer = None
        self._next_explicit_language = None
        self._explicit_language = None
        self._max_line_length = 0

    @property
    def enabled(self) -> bool:
        """Whether code block formatting is available."""
        return self._enabled

    def begin(self) -> None:
        """Initialize state for a new code block."""
        if not self._enabled:
            return

        self._code_block_text = ""
        self._formatted_lines = []
        self._lines = []
        self._lines_printed = 0
        self._max_line_length = 0

        self._explicit_language = self._next_explicit_language
        if self._explicit_language is not None:
            self._last_lexer = get_lexer_by_name(self._explicit_language)
        else:
            self._last_lexer = get_lexer_by_name("text")

        self._formatter.begin()

    def process_delimiter(self, chunk: str) -> Tuple[str, bool]:
        """Check if the chunk contains a code block delimiter.

        Holds partial matches until a delimiter is confirmed or rejected.

        Args:
            chunk: The streamed text chunk.

        Returns:
            Tuple of (output_chunk, is_delimiter).
        """
        if not self._enabled:
            return chunk, False

        self._held_chunk += chunk
        match = self._delimiter_pattern.match(self._held_chunk, partial=True)

        if not match:
            output = self._held_chunk
            self._held_chunk = ""
            return output, False

        pos = match.end()
        if pos < len(self._held_chunk):
            match_str = self._held_chunk[3:pos]
            output = self._held_chunk[pos:]
            self._held_chunk = ""

            if match_str in LANGUAGES:
                self._next_explicit_language = LANGUAGES[match_str]
            else:
                self._next_explicit_language = None

            return output, True

        # Entire chunk matches partial delimiter, hold it
        return "", False

    def print_code_block(self, chunk: str) -> None:
        """Print a chunk within a code block with syntax highlighting.

        Args:
            chunk: The text chunk to render.
        """
        if not self._enabled:
            print(chunk, end="")
            return

        terminal_width, _ = shutil.get_terminal_size()

        if len(self._lines) == 0:
            self._lines = [""]

        current_len = (
            len(self._lines[-1])
            + len(chunk)
            + 2 * self._formatter.code_pad
            + self._formatter.block_pad_left
        )
        if current_len > terminal_width:
            self._lines.append("")

        chunk = chunk.replace("\t", "    ")
        self._code_block_text += chunk
        self._lines[-1] += chunk
        self._max_line_length = max(self._max_line_length, len(self._lines[-1]))

        if "\n" in self._lines[-1]:
            split = self._lines[-1].split("\n")
            self._lines[-1] = split[0]

            try:
                if self._explicit_language is None and "\n" in chunk:
                    lexer = guess_lexer(self._code_block_text)
                    self._last_lexer = lexer
                else:
                    lexer = self._last_lexer
            except ClassNotFound:
                lexer = get_lexer_by_name("text")
                self._last_lexer = lexer

            terminal_width, terminal_height = shutil.get_terminal_size()
            if len(self._lines) > terminal_height - 1:
                start_line = len(self._lines) - (terminal_height - 1)
                display_lines = self._lines[start_line:]
            else:
                display_lines = self._lines

            padded_lines = [line.ljust(self._max_line_length) for line in display_lines]
            padded_text = "\n".join(padded_lines)
            highlighted_text = highlight(padded_text, lexer, self._formatter)
            highlighted_text = highlighted_text.replace("\n", "\033[0m\n")

            cursor_up_lines = min(len(display_lines) - 1, terminal_height - 1)
            print(f"\x1b[{cursor_up_lines}A\x1b[0G ", end="")
            print(highlighted_text, end="")

            self._lines.append(split[1])
            print(self._lines[-1], end="")
        else:
            print(chunk, end="")
