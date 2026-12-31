"""Prepare just the pinned Python guest for the independent 0.19 repair trial."""

import argparse
from pathlib import Path
import subprocess
import tempfile

from bench import terminal_verifier as linux
from . import repair_grade as grade
from .panel_setup import REMOTE
from .scorecard import require


def build(directory):
    directory = Path(directory).resolve()
    require(not directory.is_relative_to(Path(__file__).resolve().parents[1]), 'Use an external directory')
    require(not any(directory.glob(grade.IMAGE + '.cpio*')), 'Choose an empty guest directory')
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as checkout:
        def git(*args):
            subprocess.run(['git', '-c', 'core.autocrlf=false', '-c', 'core.longpaths=true', *args],
                           cwd=checkout, check=True, timeout=900, stdin=subprocess.DEVNULL)

        git('init', '--quiet')
        git('remote', 'add', 'origin', REMOTE)
        git('sparse-checkout', 'set', '--cone', 'tasks/' + grade.IMAGE)
        git('fetch', '--no-tags', '--depth=1', '--filter=blob:none', 'origin', linux.REVISION)
        git('checkout', '--quiet', '--detach', linux.REVISION)
        return linux.build(Path(checkout) / 'tasks', grade.IMAGE, directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['build', 'check'])
    parser.add_argument('directory', type=Path)
    args = parser.parse_args(argv)
    if args.action == 'build':
        print(build(args.directory))
    else:
        for component in grade.components(args.directory):
            print(component.name, linux._digest(component))


if __name__ == '__main__':
    main()
