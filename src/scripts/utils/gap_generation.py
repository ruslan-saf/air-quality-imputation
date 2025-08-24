#!/usr/bin/env python3
"""
Synthetic gap generation utilities (single source of truth).

Policy:
- English-only names and docstrings.
- Deterministic by default via provided random_state.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, List


def generate_gap_starts(
    n_samples: int,
    gap_length: int,
    missing_fraction: float = 0.05,
    pre_context_length: int = 32,
    post_context_length: int = 32,
    random_state: int | None = None,
) -> List[int]:
    """Generate non-overlapping gap start indices with valid context on both sides.

    Returns a list of start indices (0-based) for gaps of fixed length.
    """
    if gap_length <= 0:
        return []
    rng = np.random.default_rng(random_state)
    valid_start = pre_context_length
    valid_end = n_samples - gap_length - post_context_length
    if valid_end <= valid_start:
        return []

    # Approximate number of gaps by total points fraction
    n_points = max(0, int(n_samples * missing_fraction / max(1, gap_length)))
    starts: List[int] = []
    min_separation = gap_length + pre_context_length + post_context_length

    # Rejection sampling to avoid overlaps and maintain context margins
    attempts = 0
    max_attempts = n_points * 100 if n_points > 0 else 0
    while len(starts) < n_points and attempts < max_attempts:
        attempts += 1
        s = int(rng.integers(valid_start, valid_end))
        if all(abs(s - t) >= min_separation for t in starts):
            starts.append(s)
    starts.sort()
    return starts


def generate_gap_mask(
    n_samples: int,
    gap_length: int,
    missing_fraction: float = 0.05,
    pre_context_length: int = 32,
    post_context_length: int = 32,
    random_state: int | None = None,
) -> np.ndarray:
    """Create a boolean mask (True where values are missing) for synthetic gaps.

    Ensures each gap has required pre/post context and gaps do not overlap.
    """
    mask = np.zeros(n_samples, dtype=bool)
    starts = generate_gap_starts(
        n_samples,
        gap_length,
        missing_fraction=missing_fraction,
        pre_context_length=pre_context_length,
        post_context_length=post_context_length,
        random_state=random_state,
    )
    for s in starts:
        mask[s : s + gap_length] = True
    return mask


def generate_complex_gap_mask(
    n_samples: int,
    fixed_gap_lengths_and_counts: List[Tuple[int, int]],
    random_missing_fraction: float = 0.05,
    pre_context_length: int = 32,
    post_context_length: int = 32,
    random_state: int | None = None,
) -> np.ndarray:
    """Generates a complex boolean mask with fixed-size gaps and additional random gaps.

    The fixed gaps are placed first, and then additional random gaps are added
    to achieve the `random_missing_fraction` while ensuring no overlaps.
    """
    rng = np.random.default_rng(random_state)
    mask = np.zeros(n_samples, dtype=bool)
    occupied_intervals: List[Tuple[int, int]] = []

    def is_overlap(start, length):
        end = start + length
        for o_start, o_end in occupied_intervals:
            if max(start, o_start) < min(end, o_end):
                return True
        return False

    def add_gap(start, length):
        nonlocal mask, occupied_intervals
        mask[start : start + length] = True
        occupied_intervals.append((start, start + length))
        # Sort and merge for efficient overlap checking (optional, but good for many gaps)
        occupied_intervals.sort()
        # Simple merge for now, can be optimized if many overlaps occur

    # 1. Place fixed-size gaps
    for gap_length, count in fixed_gap_lengths_and_counts:
        if gap_length <= 0: continue
        num_placed = 0
        attempts = 0
        max_attempts_per_gap = 100 * count # Avoid infinite loops
        while num_placed < count and attempts < max_attempts_per_gap:
            attempts += 1
            valid_start_range = n_samples - gap_length - pre_context_length - post_context_length
            if valid_start_range <= pre_context_length: continue

            start_idx = int(rng.integers(pre_context_length, valid_start_range))

            # Check for overlap with existing gaps plus context
            extended_start = max(0, start_idx - post_context_length) # consider post_context before new gap
            extended_end = min(n_samples, start_idx + gap_length + pre_context_length) # consider pre_context after new gap

            if not is_overlap(extended_start, extended_end - extended_start):
                add_gap(start_idx, gap_length)
                num_placed += 1

    # 2. Add additional random gaps to reach random_missing_fraction
    current_missing_count = np.sum(mask)
    target_missing_count = int(n_samples * random_missing_fraction)
    remaining_to_add = max(0, target_missing_count - current_missing_count)

    if remaining_to_add > 0:
        # Prioritize single-point gaps, then short gaps (2-6 hours)
        # Proportional distribution: e.g., 30% single, 70% short
        n_single_target = int(remaining_to_add * 0.3)
        n_short_target = remaining_to_add - n_single_target

        # Try to add single-point gaps
        available_indices = np.where(~mask)[0]
        single_indices = rng.choice(available_indices, min(n_single_target, len(available_indices)), replace=False)
        for s_idx in single_indices:
            if not is_overlap(s_idx, 1):
                add_gap(s_idx, 1)

        # Try to add short gaps (2-6 hours)
        current_missing_count = np.sum(mask) # Update after single gaps
        remaining_to_add = max(0, target_missing_count - current_missing_count)
        if remaining_to_add > 0:
            current_short_added = 0
            attempts = 0
            max_attempts_short = 100 * (remaining_to_add // 2) + 1 # Rough estimate

            while current_short_added < n_short_target and attempts < max_attempts_short:
                attempts += 1
                gap_len = rng.integers(2, 7)  # 2 to 6 hours
                available_indices_for_short = np.where(~mask)[0]
                if len(available_indices_for_short) == 0: break
                
                # Ensure there's enough space for the gap length
                if len(available_indices_for_short) < gap_len: continue

                start_idx_candidates = available_indices_for_short[available_indices_for_short <= n_samples - gap_len - post_context_length]
                start_idx_candidates = start_idx_candidates[start_idx_candidates >= pre_context_length]

                if len(start_idx_candidates) == 0: continue
                
                start_idx = rng.choice(start_idx_candidates)

                # Check for overlap with existing gaps + context
                extended_start = max(0, start_idx - post_context_length)
                extended_end = min(n_samples, start_idx + gap_len + pre_context_length)
                if not is_overlap(extended_start, extended_end - extended_start):
                    add_gap(start_idx, gap_len)
                    current_short_added += gap_len

    return mask

__all__ = [
    "generate_gap_starts",
    "generate_gap_mask",
    "generate_complex_gap_mask",
]


