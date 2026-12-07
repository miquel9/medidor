"""Segmentation of the object to be measured."""

from medidor.segmentation.classical import Segment, segment_grabcut, segment_objects

__all__ = ["Segment", "segment_grabcut", "segment_objects"]
