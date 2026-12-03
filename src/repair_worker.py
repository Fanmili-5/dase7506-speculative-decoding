"""Linux subprocess entry point for the official HumanEvalFix unit-test audit."""
import ast
import ctypes
import errno
import json
import os
import random
import resource
import sys

# Preload the standard-library modules used by the Python tasks before the
# worker loses filesystem access. Isolated interpreters get a fixed random seed.
import bisect, collections, copy, datetime, decimal, fractions, functools
import hashlib, heapq, itertools, math, operator, re, statistics, string, typing
import calendar, cmath, enum, sysconfig, unicodedata
from collections import abc

extended = sys.argv[1:] in (["evalplus"], ["evalplus-prime"])
if extended:
    import numpy as np
    # Load numerical comparison code before dropping filesystem access.
    np.allclose([1.], [1.00001])
source, entry_point, tests, prompt = json.load(sys.stdin)
random.seed(7506)
cpu_seconds = (60 if sys.argv[1:] == ["evalplus-prime"] else 12) if extended else 2
resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
memory_limit = (768 if extended else 256) << 20
resource.setrlimit(resource.RLIMIT_AS, (memory_limit, memory_limit))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

# Unlisted system calls return EPERM. No file open,
# process creation, network communication, or file-descriptor I/O is needed
# after loading the data. Only the numeric process exit status is observed.
sec = ctypes.CDLL("libseccomp.so.2")
sec.seccomp_init.argtypes = [ctypes.c_uint32]
sec.seccomp_init.restype = ctypes.c_void_p
sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
sec.seccomp_load.argtypes = [ctypes.c_void_p]
if os.geteuid() == 0:
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
ctx = sec.seccomp_init(0x00050000 | errno.EPERM)
if not ctx:
    raise RuntimeError("Unable to initialize seccomp")
for name in ("brk", "mmap", "munmap", "mremap", "madvise", "futex", "clock_gettime",
             "rt_sigaction", "rt_sigprocmask", "rt_sigreturn", "getpid", "exit", "exit_group"):
    nr = sec.seccomp_syscall_resolve_name(name.encode())
    if nr >= 0 and sec.seccomp_rule_add(ctx, 0x7fff0000, nr, 0) != 0:
        raise RuntimeError("Unable to install syscall rule")
if sec.seccomp_load(ctx) != 0:
    raise RuntimeError("Unable to activate seccomp")

# Some official tests call a helper defined in the question, e.g. encode_cyclic.
# Keep the trusted fixture and test namespace separate from the submitted code.
fixture = ast.parse(prompt)
fixture.body = [node for node in fixture.body
                if not (isinstance(node, ast.FunctionDef) and node.name == entry_point)]
test_globals = {}
exec(compile(fixture, "<question fixture>", "exec"), test_globals)
try:
    module = ast.parse(source)
    if not any(isinstance(node, ast.FunctionDef) and node.name == entry_point for node in module.body):
        os._exit(21)
    candidate = {"__name__": "candidate"}
    exec(compile(module, "<candidate>", "exec"), candidate)
    # The pinned test string includes the final check(entry_point) invocation.
    test_globals[entry_point] = candidate[entry_point]
    random.seed(7506)
    exec(compile(tests, "<official tests>", "exec"), test_globals)
except SyntaxError:
    os._exit(22)
except AssertionError:
    os._exit(23)
except PermissionError:
    os._exit(26)
except BaseException:
    os._exit(24)
os._exit(20)
