# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

import unittest
from types import SimpleNamespace

import torch
from PIL import Image

from dreamlite2.pipelines.dreamlite2.pipeline_common import encode_reference_images


class FakeVAE:
    config = {}
    dtype = torch.float32

    def __init__(self):
        self.shapes = []

    def encode(self, pixels):
        self.shapes.append(tuple(pixels.shape))
        return SimpleNamespace(latent=torch.zeros(1, 4, 2, 2))


class ReferenceImageModeTests(unittest.TestCase):
    def test_common_pil_modes_reach_vae_as_rgb(self):
        for mode in ("RGB", "RGBA", "L", "P"):
            with self.subTest(mode=mode):
                vae = FakeVAE()
                encode_reference_images(
                    [Image.new(mode, (16, 16))],
                    vae,
                    height=16,
                    width=16,
                    device="cpu",
                    dtype=torch.float32,
                )
                self.assertEqual(vae.shapes, [(1, 3, 16, 16)])


if __name__ == "__main__":
    unittest.main()
