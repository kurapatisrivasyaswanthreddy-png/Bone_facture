#!/usr/bin/env python3
"""Run YOLO26n Training"""
import os, sys
sys.path.insert(0, os.path.abspath('.'))
from scripts.yolo26.train import main

if __name__ == '__main__':
    main()
