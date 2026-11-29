"""Scripted stand-in for the proposer model, used by real_e2e.py --oracle. Reads apg's prompt on stdin."""
import json, re, sys

p = sys.stdin.read()
if "Lesson:" in p and "Evidence:" not in p:  # split a lesson into its instructions
    text = " ".join(p.split("Lesson:")[-1].split())
    print(json.dumps({"parts": [x for x in re.split(r"(?<=[.!?])\s+", text) if x]}))
    sys.exit()
e, _, known = p.split("Evidence:")[-1].partition("Lessons the agent already has:")
e = e.split("Already tried")[0]
old = [path for path, text in re.findall(r"^- (rules/\S+): (.*)$", known, re.M) if "CHANGELOG" in text]
if "__all__" in e:
    print(json.dumps({"kind": "rule", "name": "export-all", "content": "List every new function in its module __all__."}))
elif "CHANGELOG" in e:
    print(json.dumps({"kind": "rule", "name": "changelog",
                      "content": "Add a line - added <name> to CHANGELOG.md for every new function.",
                      **({"replaces": old} if old else {})}))  # a changelog lesson that still fails is the stale one
else:
    print("{}")
