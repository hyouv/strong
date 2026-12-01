"""JSON-lines policy endpoint: {"frame": observation, "prep_steps": 0}."""
import argparse
import json
import sys

from .policy import RulePolicy


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    policy = RulePolicy()
    for line in sys.stdin:
        request = json.loads(line)
        frame = request.get('frame', request)
        key = policy.act(frame, request.get('prep_steps', 0))
        print(json.dumps({'action_key': key, 'action': frame['actions'][key]}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
