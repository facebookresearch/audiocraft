# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch

from audiocraft.quantization.vq import ResidualVectorQuantizer


class TestResidualVectorQuantizer:

    def test_rvq(self):
        x = torch.randn(1, 16, 2048, requires_grad=True)
        vq = ResidualVectorQuantizer(n_q=8, dimension=16, bins=8)
        res = vq(x, 1.)
        assert res.x.shape == torch.Size([1, 16, 2048])
        res.x.sum().backward()
        assert torch.allclose(x.grad.data, torch.ones(1))

    def test_synced_centroids_use_averaged_ema_statistics(self):
        def step(frames):
            rvq = ResidualVectorQuantizer(
                n_q=2, dimension=1, bins=2, kmeans_init=False, decay=0.5,
                threshold_ema_dead_code=0)
            rvq.set_num_codebooks(1)
            book = rvq.vq.layers[0]._codebook
            book.embed.copy_(torch.tensor([[0.], [10.]]))
            book.cluster_size.fill_(2)
            book.embed_avg.copy_(2 * book.embed)
            rvq(torch.tensor(frames).reshape(1, 1, -1), 1)
            return rvq

        def sync(left, right):
            rvq, other = step(left), step(right)
            inactive = rvq.vq.layers[1]._codebook
            inactive.embed.copy_(other.vq.layers[1].codebook)
            before = inactive.embed.clone()
            # Reproduce sync_model's elementwise buffer average on one replica.
            for a, b in zip(rvq.buffers(), other.buffers()):
                a.copy_((a + b) / 2)
            rvq.refresh_codebooks_()
            torch.testing.assert_close(inactive.embed, before)
            return rvq.vq.layers[0].codebook

        # Same frames, different per-rank assignment counts for code zero.
        first = sync([0., 0.], [2., 10.])
        second = sync([0., 10.], [0., 2.])
        torch.testing.assert_close(first, second)
        # Mean EMA sum = 0.5 and count = 1.75 before Laplace smoothing.
        torch.testing.assert_close(first[0, 0], torch.tensor(2. / 7), atol=1e-5, rtol=0)
