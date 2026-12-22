"""Steer a goal-reaching policy along a polyline by feeding it a "carrot" goal a fixed distance ahead."""

from __future__ import annotations

import torch


class Carrot:
    def __init__(self, start_xy, route, lead: float = 0.45, advance_radius: float = 0.35):
        self.route = list(route)
        self.lead = lead
        self.advance_radius = advance_radius
        self.seg = 0
        self._pts = torch.tensor([tuple(start_xy), *self.route], dtype=torch.float32)

    @property
    def on_last_segment(self) -> bool:
        return self.seg == len(self.route) - 1

    def __call__(self, pos_xy: torch.Tensor) -> torch.Tensor:
        """Goal ``lead`` metres ahead of ``pos_xy``'s projection on the route (advances segments as it goes)."""
        pts = self._pts.to(pos_xy.device)
        while self.seg < len(self.route) - 1 and torch.linalg.norm(pts[self.seg + 1] - pos_xy) < self.advance_radius:
            self.seg += 1
        a, b = pts[self.seg], pts[self.seg + 1]
        ab = b - a
        t = ((pos_xy - a) @ ab / (ab @ ab)).clamp(0.0, 1.0)
        proj = a + t * ab
        remaining = torch.linalg.norm(b - proj)
        target = proj + ab / torch.linalg.norm(ab) * min(self.lead, remaining.item())
        if remaining < self.lead and self.seg + 1 < len(self.route):
            nxt = pts[self.seg + 2] - b
            target = b + nxt / torch.linalg.norm(nxt) * (self.lead - remaining)
        return target

    def finished(self, pos_xy: torch.Tensor, tol: float = 0.1) -> bool:
        end = self._pts[-1].to(pos_xy.device)
        return self.on_last_segment and bool(torch.linalg.norm(end - pos_xy) < tol)
