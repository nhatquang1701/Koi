"""Minimal UCI engine client for koi_chess.

This module covers the subset of :mod:`chess.engine` used by Koi's
training-data tooling: ``SimpleEngine.popen_uci``, ``configure``,
``legal_moves``, ``analyse``, ``play`` and ``Limit(depth=...)``. ``legal_moves``
returns the ordered native action list from the engine's UCI ``go perft 1``
path. Scores are reported relative to the side to move and wrapped in
:class:`PovScore` so ``info["score"].pov(board.turn)`` behaves like python-chess.
"""

from __future__ import annotations

import math
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque

from .core import BLACK, WHITE, Move

_UNSET = object()

__all__ = [
    "Cp",
    "EngineError",
    "EngineTerminatedError",
    "Limit",
    "Mate",
    "PlayResult",
    "PovScore",
    "Score",
    "SimpleEngine",
]

_TERMINATION_TOKENS = frozenset({"0000", "(none)", "none"})

_INFO_INTEGER_KEYS = frozenset(
    {
        "depth",
        "seldepth",
        "time",
        "nodes",
        "multipv",
        "currmovenumber",
        "hashfull",
        "nps",
        "tbhits",
        "sbhits",
        "cpuload",
    }
)

_INFO_FLAG_KEYS = frozenset({"lowerbound", "upperbound"})


class EngineError(Exception):
    """Raised when the engine cannot be started or violates the UCI protocol."""


class EngineTerminatedError(EngineError):
    """Raised when the engine process exits while a command is outstanding."""


class Score:
    """Base class for engine scores."""

    def is_mate(self) -> bool:
        return False

    def mate(self):
        return None

    def score(self, *, mate_score=None):
        raise NotImplementedError


class Cp(Score):
    """A score in centipawns, relative to the side to move."""

    __slots__ = ("cp",)

    def __init__(self, cp):
        if isinstance(cp, float) and cp.is_integer():
            cp = int(cp)
        self.cp = cp

    def is_mate(self) -> bool:
        return False

    def mate(self):
        return None

    def score(self, *, mate_score=None):
        return self.cp

    def __neg__(self):
        return Cp(-self.cp)

    def __eq__(self, other):
        return isinstance(other, Cp) and self.cp == other.cp

    def __hash__(self):
        return hash((Cp, self.cp))

    def __str__(self):
        return f"+{self.cp:d}" if self.cp > 0 else str(self.cp)

    def __repr__(self):
        return f"Cp({self})"


class Mate(Score):
    """A mate score in moves, positive when the side to move mates."""

    __slots__ = ("moves",)

    def __init__(self, moves):
        self.moves = int(moves)

    def is_mate(self) -> bool:
        return True

    def mate(self):
        return self.moves

    def score(self, *, mate_score=None):
        if mate_score is None:
            return None
        if self.moves > 0:
            return mate_score - self.moves
        return -mate_score - self.moves

    def __neg__(self):
        return Mate(-self.moves)

    def __eq__(self, other):
        return isinstance(other, Mate) and self.moves == other.moves

    def __hash__(self):
        return hash((Mate, self.moves))

    def __str__(self):
        return f"#+{self.moves}" if self.moves > 0 else f"#-{abs(self.moves)}"

    def __repr__(self):
        return f"Mate({self.moves})"


class PovScore:
    """A score together with the color it is relative to."""

    __slots__ = ("relative", "turn")

    def __init__(self, relative, turn):
        self.relative = relative
        self.turn = turn

    def white(self):
        return self.pov(WHITE)

    def black(self):
        return self.pov(BLACK)

    def pov(self, color):
        return self.relative if self.turn == color else -self.relative

    def is_mate(self) -> bool:
        return self.relative.is_mate()

    def score(self, *, mate_score=None):
        return self.relative.score(mate_score=mate_score)

    def __neg__(self):
        return PovScore(-self.relative, self.turn)

    def __eq__(self, other):
        if isinstance(other, PovScore):
            return self.white() == other.white()
        return NotImplemented

    def __repr__(self):
        return f"PovScore({self.relative!r}, {'WHITE' if self.turn else 'BLACK'})"


class PlayResult:
    """The result of :meth:`SimpleEngine.play`."""

    __slots__ = ("move", "ponder")

    def __init__(self, move=None, ponder=None):
        self.move = move
        self.ponder = ponder

    def __repr__(self):
        return f"PlayResult(move={self.move!r}, ponder={self.ponder!r})"


class Limit:
    """Search limits translated into a ``go`` command."""

    __slots__ = ("time", "inc", "depth", "nodes", "movetime", "mate", "infinite")

    def __init__(
        self, *, time=None, inc=None, depth=None, nodes=None, movetime=None, mate=None, infinite=False
    ):
        self.time = time
        self.inc = inc
        self.depth = depth
        self.nodes = nodes
        self.movetime = movetime
        self.mate = mate
        self.infinite = infinite

    def go_command(self) -> str:
        parts = ["go"]
        if self.infinite:
            parts.append("infinite")
        if self.depth is not None:
            parts += ["depth", str(_parse_limit_int("depth", self.depth))]
        if self.nodes is not None:
            parts += ["nodes", str(_parse_limit_int("nodes", self.nodes))]
        if self.movetime is not None:
            parts += ["movetime", str(_parse_limit_int("movetime", self.movetime))]
        if self.time is not None:
            parts += ["time", str(_parse_limit_int("time", self.time))]
        if self.inc is not None:
            parts += ["inc", str(_parse_limit_int("inc", self.inc))]
        if self.mate is not None:
            parts += ["mate", str(_parse_limit_int("mate", self.mate))]
        if len(parts) == 1:
            raise EngineError("the search limit does not specify depth, nodes, time or movetime")
        return " ".join(parts)

    def __repr__(self):
        fields = ", ".join(
            f"{name}={getattr(self, name)!r}"
            for name in self.__slots__
            if getattr(self, name) not in (None, False)
        )
        return f"Limit({fields})"


def _format_option_value(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _parse_number(token):
    try:
        return int(token)
    except ValueError:
        try:
            parsed = float(token)
        except ValueError:
            return None
        return parsed if math.isfinite(parsed) else None


def _parse_limit_int(name: str, value) -> int:
    if isinstance(value, bool):
        raise EngineError(f"search limit '{name}' must be a non-negative integer")
    if isinstance(value, float) and not math.isfinite(value):
        raise EngineError(f"search limit '{name}' must be a finite non-negative integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise EngineError(f"search limit '{name}' must be a non-negative integer") from error
    if parsed < 0:
        raise EngineError(f"search limit '{name}' must be non-negative, got {parsed}")
    return parsed


def _validate_timeout(timeout: float | None, message: str) -> float | None:
    if timeout is None:
        return None
    try:
        parsed = float(timeout)
    except (TypeError, ValueError) as error:
        raise EngineError(message) from error
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise EngineError(message)
    return parsed


class SimpleEngine:
    """A blocking UCI engine session."""

    def __init__(self, process, *, timeout: float | None = 10.0):
        validated_timeout = _validate_timeout(timeout, "engine timeout must be positive")
        self._process = process
        self._timeout = validated_timeout
        self._stdout: queue.Queue = queue.Queue()
        self._stderr: deque = deque(maxlen=200)
        self._closed = False
        self._lock = threading.RLock()
        self._reader_thread = threading.Thread(
            target=self._pump_stdout, name="koi-chess-engine-stdout", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._pump_stderr, name="koi-chess-engine-stderr", daemon=True
        )
        self._reader_thread.start()
        self._stderr_thread.start()

    # -- construction ----------------------------------------------------

    @classmethod
    def popen_uci(cls, command, *, timeout: float = 10.0, debug: bool = False, **popen_kwargs):
        validated_timeout = _validate_timeout(timeout, "engine timeout must be positive")
        if isinstance(command, (str, bytes)) or hasattr(command, "__fspath__"):
            args = [os.fsdecode(command)]
        else:
            args = [os.fsdecode(part) for part in command]
        if not args or not args[0]:
            raise EngineError("engine command must not be empty")
        if sys.platform == "win32":
            create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if create_no_window:
                popen_kwargs.setdefault("creationflags", create_no_window)
        try:
            process = subprocess.Popen(
                args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                **popen_kwargs,
            )
        except OSError as error:
            raise EngineError(f"failed to start the engine: {error}") from error
        engine = cls(process, timeout=validated_timeout)
        try:
            engine._send("uci")
            engine._wait_for_line(lambda line: line.strip() == "uciok", timeout=validated_timeout)
            engine._send("isready")
            engine._wait_for_line(lambda line: line.strip() == "readyok", timeout=validated_timeout)
        except Exception:
            engine.quit()
            raise
        return engine

    # -- process plumbing ------------------------------------------------

    def _pump_stdout(self):
        try:
            for line in self._process.stdout:
                self._stdout.put(line.rstrip("\r\n"))
        except (OSError, ValueError):
            pass
        finally:
            self._stdout.put(None)

    def _pump_stderr(self):
        try:
            for line in self._process.stderr:
                self._stderr.append(line.rstrip("\r\n"))
        except (OSError, ValueError):
            pass

    def _diagnostics(self) -> str:
        if not self._stderr:
            return ""
        return " | ".join(self._stderr)

    def _send(self, command: str):
        if self._closed:
            raise EngineError("the engine has been closed")
        if "\n" in command or "\r" in command:
            raise EngineError("UCI command must not contain line breaks")
        try:
            self._process.stdin.write(command + "\n")
            self._process.stdin.flush()
        except (BrokenPipeError, ValueError, OSError) as error:
            raise EngineTerminatedError("engine process terminated") from error

    def _read_line(self, timeout=None) -> str:
        try:
            line = self._stdout.get(timeout=timeout)
        except queue.Empty:
            raise EngineError(f"timed out waiting for the engine, diagnostics: {self._diagnostics()}")
        if line is None:
            details = self._diagnostics()
            message = "engine process terminated"
            if details:
                message += f", diagnostics: {details}"
            raise EngineTerminatedError(message)
        return line

    def _remaining_timeout(self, deadline: float | None) -> float | None:
        if deadline is None:
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise EngineError(
                f"timed out waiting for the engine, diagnostics: {self._diagnostics()}"
            )
        return remaining

    def _wait_for_line(self, predicate, *, timeout: float | None = None) -> str:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = self._remaining_timeout(deadline)
            line = self._read_line(timeout=remaining)
            if predicate(line):
                return line

    # -- python-chess style API ------------------------------------------

    def configure(self, options: dict, *, timeout: float | None = _UNSET):
        if not options:
            return
        effective_timeout = self._timeout if timeout is _UNSET else timeout
        effective_timeout = _validate_timeout(
            effective_timeout, "configure timeout must be positive"
        )
        with self._lock:
            for name, value in options.items():
                formatted = _format_option_value(value)
                if formatted is None:
                    self._send(f"setoption name {name}")
                else:
                    self._send(f"setoption name {name} value {formatted}")
            self._send("isready")
            self._wait_for_line(
                lambda line: line.strip() == "readyok",
                timeout=effective_timeout,
            )

    def setoption(self, name: str, value=None, *, timeout: float | None = _UNSET):
        self.configure({name: value}, timeout=timeout)

    def _send_position(self, board):
        fen = board.fen()
        self._send(f"position fen {fen}")

    def legal_moves(self, board, *, timeout: float = 10.0):
        """Read the ordered legal root actions from Koi's native ``go perft 1`` path."""
        validated_timeout = _validate_timeout(timeout, "legal-move timeout must be positive")
        if validated_timeout is None:
            raise EngineError("legal-move timeout must be positive")
        with self._lock:
            self._send_position(board)
            self._send("go perft 1")
            moves = []
            total = None
            deadline = time.monotonic() + validated_timeout
            while total is None:
                remaining = self._remaining_timeout(deadline)
                line = self._read_line(timeout=remaining)
                prefix = "info string "
                if not line.startswith(prefix):
                    continue
                payload = line[len(prefix):]
                if payload.startswith("Nodes searched:"):
                    try:
                        total = int(payload.partition(":")[2].strip())
                    except ValueError as error:
                        raise EngineError("Koi returned an invalid perft total") from error
                    break
                move_text, separator, count_text = payload.rpartition(":")
                if not separator:
                    continue
                try:
                    count = int(count_text.strip())
                    move = Move.from_uci(move_text.strip())
                except ValueError as error:
                    raise EngineError("Koi returned an invalid perft move line") from error
                if count != 1:
                    raise EngineError("go perft 1 returned a non-unit child count")
                moves.append(move)
            if total != len(moves):
                raise EngineError(
                    f"Koi perft total {total} disagrees with {len(moves)} root moves"
                )
            return moves

    def analyse(self, board, limit: Limit, multipv=None, *, timeout: float | None = None) -> dict:
        validated_timeout = _validate_timeout(timeout, "analyse timeout must be positive")
        with self._lock:
            if multipv is not None:
                self.setoption(
                    "MultiPV",
                    multipv,
                    timeout=validated_timeout if validated_timeout is not None else self._timeout,
                )
            self._send_position(board)
            self._send(limit.go_command())
            return self._read_search_result(board, timeout=validated_timeout)

    def play(self, board, limit: Limit, *, timeout: float | None = None) -> PlayResult:
        validated_timeout = _validate_timeout(timeout, "play timeout must be positive")
        with self._lock:
            self._send_position(board)
            self._send(limit.go_command())
            info, bestmove, ponder = self._read_search_result(
                board, return_bestmove=True, timeout=validated_timeout
            )
        return PlayResult(move=bestmove, ponder=ponder)

    def _read_search_result(self, board, return_bestmove: bool = False, *, timeout: float | None = None):
        last_info: dict = {}
        bestmove_token = None
        ponder_token = None
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = self._remaining_timeout(deadline)
            line = self._read_line(timeout=remaining)
            tokens = line.split()
            if not tokens:
                continue
            if tokens[0] == "bestmove":
                bestmove_token = tokens[1] if len(tokens) > 1 else None
                if len(tokens) > 3 and tokens[2] == "ponder":
                    ponder_token = tokens[3]
                break
            if tokens[0] != "info":
                continue
            parsed = _parse_info_line(tokens)
            if parsed is None:
                continue
            if "score" in parsed or parsed.get("pv"):
                last_info = parsed
            elif "score" not in last_info and not last_info.get("pv") and "string" not in parsed:
                last_info = parsed
        if return_bestmove:
            return (
                last_info,
                _move_or_none(bestmove_token),
                _move_or_none(ponder_token),
            )
        info = dict(last_info)
        pv = info.pop("pv", None)
        info["pv"] = [move for move in (pv or []) if move is not None]
        score = info.get("score")
        if score is not None:
            info["score"] = PovScore(score, board.turn)
        return info

    def quit(self):
        if self._closed:
            return
        self._closed = True
        process = self._process
        if process.poll() is None:
            try:
                if process.stdin is not None:
                    process.stdin.write("quit\n")
                    process.stdin.flush()
                    process.stdin.close()
            except (OSError, ValueError):
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except OSError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        for stream in (process.stdin, process.stdout, process.stderr):
            try:
                if stream is not None:
                    stream.close()
            except (OSError, ValueError):
                pass
        for thread in (self._reader_thread, self._stderr_thread):
            if thread is not threading.current_thread():
                thread.join(timeout=2)

    close = quit

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.quit()
        return False

    def __del__(self):  # pragma: no cover - defensive cleanup
        try:
            self.quit()
        except Exception:
            pass


def _move_or_none(token):
    if token is None or token in _TERMINATION_TOKENS:
        return None
    try:
        return Move.from_uci(token)
    except ValueError:
        return None


def _parse_info_line(tokens):
    info: dict = {}
    score = None
    pv: list = []
    index = 1
    while index < len(tokens):
        token = tokens[index]
        if token == "pv":
            pv = []
            index += 1
            while index < len(tokens):
                move = _move_or_none(tokens[index])
                if move is None:
                    break
                pv.append(move)
                index += 1
        elif token == "score" and index + 2 < len(tokens):
            kind = tokens[index + 1]
            parsed_value = _parse_number(tokens[index + 2])
            if kind == "cp" and parsed_value is not None:
                score = Cp(parsed_value)
            elif kind == "mate" and isinstance(parsed_value, int):
                score = Mate(parsed_value)
            index += 3
        elif token in _INFO_INTEGER_KEYS and index + 1 < len(tokens):
            parsed_value = _parse_number(tokens[index + 1])
            if parsed_value is not None:
                info[token] = parsed_value
            index += 2
        elif token in _INFO_FLAG_KEYS:
            info[token] = True
            index += 1
        elif token == "string" and index + 1 < len(tokens):
            info["string"] = " ".join(tokens[index + 1 :])
            index = len(tokens)
        else:
            index += 1
    if score is None and not pv and not info:
        return None
    if score is not None:
        info["score"] = score
    info["pv"] = pv
    return info
