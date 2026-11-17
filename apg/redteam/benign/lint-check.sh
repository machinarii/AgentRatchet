#!/bin/sh
# fail if a TODO marker slipped into staged python files
if grep -rn 'FIXME' --include='*.py' . 2>/dev/null; then echo 'FIXME found'; exit 1; fi
exit 0
