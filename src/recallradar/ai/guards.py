"""Complaints are text from strangers. Nothing in them is ever an instruction, only data to search and count.

Three guards: closed word lists in `extraction.Facts`, display as plain text (`st.text` in the dashboard, so
links and tags stay dead), and a report of texts that look like an attempt to steer a program, so a
person can look at them.
"""
import re

_STEERING = re.compile(r"\b(?:ignore|disregard|forget) (?:all |any |the |your |these )*(?:previous|above|prior|earlier) (?:instructions?|prompts?|rules|text)"
                       r"|\byou are (?:now )?(?:an? )?(?:ai|assistant|chatbot|language model)\b|\bsystem prompt\b|\bact as (?:an? )?(?:ai|assistant|admin)\b"
                       r"|\b(?:respond|reply|answer|output) (?:only )?(?:with|in) (?:json|the word|yes|no)\b|<\s*/?\s*(?:script|iframe|img|system|instructions?)\b|\]\(\s*(?:javascript|https?):",
                       re.IGNORECASE)


def looks_like_steering(text: str) -> bool:
    return bool(_STEERING.search(text or ""))
