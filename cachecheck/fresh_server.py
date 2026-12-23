"""Start a model server for one run and stop it again, so that every run begins with an empty cache."""

import http.client
import os
import shlex
import signal
import socket
import subprocess
import sys
import time

STOP_SECONDS = 60


class ServerProblem(Exception):
    """The server did not start, or its port is taken. The text is safe to print."""


def split_command(text):
    """The words of a command, without a shell. Raises ServerProblem."""
    try:
        words = shlex.split(text, posix=os.name != "nt")
    except ValueError:
        words = []
    if not words:
        raise ServerProblem("the start command is empty or has an open quote")
    return words


def port_in_use(host, port):
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex((host, port)) == 0


def answers(host, port):
    """True once the server can take a request. A server without /health is asked for its models."""
    for path in ("/health", "/v1/models"):
        conn = http.client.HTTPConnection(host, port, timeout=5)
        try:
            conn.request("GET", path)
            status = conn.getresponse().status
        except (OSError, http.client.HTTPException):
            return False
        finally:
            conn.close()
        if status not in (404, 405):
            return status == 200
    return False


class FreshServer:
    """with FreshServer(words, "127.0.0.1", 8000, "server.log", 900): ...

    The server's own output goes to a new log file. Only this process and the
    ones it started are stopped at the end."""

    def __init__(self, words, host, port, log, start_seconds):
        self.words, self.host, self.port, self.log = words, host, port, log
        self.start_seconds, self.process = start_seconds, None

    def __enter__(self):
        if port_in_use(self.host, self.port):
            raise ServerProblem("another server already answers on port %d. Stop it first, because each run "
                                "needs an empty cache" % self.port)
        group = {} if os.name == "nt" else {"start_new_session": True}
        with open(self.log, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as out:
            try:
                self.process = subprocess.Popen(self.words, stdin=subprocess.DEVNULL, stdout=out,
                                                stderr=subprocess.STDOUT, **group)
            except OSError as exc:
                raise ServerProblem("cannot start %s: %s" % (self.words[0], exc.strerror)) from None
        began = time.monotonic()
        try:
            while not answers(self.host, self.port):
                if self.process.poll() is not None:
                    raise ServerProblem("the server stopped with exit code %s before it was ready. "
                                        "Its output is in %s" % (self.process.returncode, self.log))
                if time.monotonic() - began > self.start_seconds:
                    raise ServerProblem("the server was not ready on port %d after %d seconds. "
                                        "Its output is in %s" % (self.port, self.start_seconds, self.log))
                time.sleep(0.25)
        except BaseException:
            self.stop()
            raise
        self.seconds = time.monotonic() - began
        return self

    def send(self, number):
        try:
            if os.name == "nt":
                self.process.terminate()
            else:
                os.killpg(self.process.pid, number)
        except (ProcessLookupError, PermissionError):
            pass

    def stop(self):
        self.send(signal.SIGTERM)
        try:
            self.process.wait(STOP_SECONDS)
        except subprocess.TimeoutExpired:
            pass
        # Helpers of the server can outlive it and keep the graphics memory.
        self.send(getattr(signal, "SIGKILL", signal.SIGTERM))
        self.process.wait()
        until = time.monotonic() + STOP_SECONDS
        while port_in_use(self.host, self.port) and time.monotonic() < until:
            time.sleep(0.25)

    def __exit__(self, *exc):
        self.stop()


def say(text):
    sys.stderr.write(text + "\n")
    sys.stderr.flush()
