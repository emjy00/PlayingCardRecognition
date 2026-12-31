"""Frozen entry point. No camera is used by the diagnostic command."""
from privacy import redact
import multiprocessing
import os
import sys
import traceback
from pathlib import Path

if __name__ == '__main__':
    multiprocessing.freeze_support()
    from workspace import ROOT
    diagnostic = '--self-test' in sys.argv
    if diagnostic:
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    try:
        import desktop
        if diagnostic:
            from diagnostics import run
            run()
            (ROOT/'diagnostic.txt').write_text('OK', encoding='utf8')
        else:
            desktop.main()
    except Exception:
        (ROOT/('diagnostic.txt' if diagnostic else 'startup-error.log')).write_text(
            redact(traceback.format_exc()), encoding='utf8')
        if not diagnostic:
            raise RuntimeError('Startup failed. See startup-error.log') from None
        sys.exit(1)
