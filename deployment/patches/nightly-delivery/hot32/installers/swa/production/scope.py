"""Identify the target replay builder without changing other cache groups."""

from contextlib import contextmanager
from contextvars import ContextVar

_ACTIVE_BUILDER = ContextVar("hot32_swa_target_builder", default=None)
_FIRST_USE = set()


@contextmanager
def target_builder(builder):
    token = _ACTIVE_BUILDER.set(builder)
    try:
        yield
    finally:
        _ACTIVE_BUILDER.reset(token)


def is_target_builder(builder):
    return _ACTIVE_BUILDER.get() is builder


def note_live_writer(rows, block):
    if rows in _FIRST_USE:
        return
    from vllm.logger import logger

    logger.info("XMD_HOT32_SWA_SLOT_FIRST_USE rows=%d block=%d", rows, block)
    _FIRST_USE.add(rows)
