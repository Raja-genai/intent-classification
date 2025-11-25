#!/usr/bin/env python3
"""infer_intent.py
Load saved pipeline and run inference on provided text or interactive shell.
"""
import argparse
import joblib
import sys

def main(args):
    pipe = joblib.load(args.model)
    if args.text:
        print(pipe.predict([args.text])[0])
    else:
        print("Enter text (empty line to quit):")
        while True:
            line = sys.stdin.readline().strip()
            if not line:
                break
            print('Intent:', pipe.predict([line])[0])

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--text', default=None)
    args = parser.parse_args()
    main(args)
