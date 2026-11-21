"""Test DigitalDNANet forward pass, shapes, and masking (Section 8.2 & 15)."""

import torch
import pytest

from digitaldna.models.dna_net import DigitalDNANet


def test_dna_net_forward_shapes():
    """Verify DigitalDNANet output dimensions."""
    B, T = 4, 10
    d_acad, d_beh, d_eng, d_static = 12, 10, 8, 4
    enc, hid = 16, 32

    net = DigitalDNANet(
        d_acad=d_acad,
        d_beh=d_beh,
        d_eng=d_eng,
        d_static=d_static,
        enc=enc,
        hid=hid,
        drop=0.1,
        modality_dropout=0.0,
    )

    xa = torch.randn(B, T, d_acad)
    xb = torch.randn(B, T, d_beh)
    xe = torch.randn(B, T, d_eng)
    xs = torch.randn(B, d_static)

    logits, h = net(xa, xb, xe, xs)

    assert logits.shape == (B, T), f"Expected logits shape {(B, T)}, got {logits.shape}"
    assert h.shape == (B, T, hid), f"Expected hidden shape {(B, T, hid)}, got {h.shape}"
