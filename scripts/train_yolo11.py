#!/usr/bin/env python3
"""Run YOLO11n Training"""
import os, sys
sys.path.insert(0, os.path.abspath('.'))
from scripts.yolo11.train import main

if __name__ == '__main__':
    main()
