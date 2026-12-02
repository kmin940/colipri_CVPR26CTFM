# COLIPRI: Grad-CAM of the challenge linear probe

Every change is marked `# GRAD-CAM`. gradcam_LP.py adapted from extract_features_lp.py.

- **Logits:** the logit `w · emb + b` of the linear probe, computed on your 864-d `amax` feature in [`extract_features`](gradcam_LP.py#L133-L143). The probe is loaded by [`load_probe`](gradcam_utils.py#L21) and applied by [`probe_logit`](gradcam_utils.py#L44).
- **Layer:** `final_out`, the output of `eva.norm`, which is the token tensor your feature pools. `blockK` gives `blocks[K].norm1` instead. See [L228-L235](gradcam_LP.py#L228-L235).
  - `eva.norm` is the encoder's final `nn.LayerNorm` after the 16 pre-norm blocks, so `A` is the normed token tensor. It is defined at [eva.py L131](https://github.com/MIC-DKFZ/dynamic-network-architectures/blob/d35f85c7b92cbf3e9443b412fdc7c81f8e2e7b12/dynamic_network_architectures/building_blocks/eva.py#L131) and applied at [L208](https://github.com/MIC-DKFZ/dynamic-network-architectures/blob/d35f85c7b92cbf3e9443b412fdc7c81f8e2e7b12/dynamic_network_architectures/building_blocks/eva.py#L208) (`dynamic-network-architectures` v0.4.4).
- **Grad-CAM:** the input volume is the only autograd leaf, and the script runs one `logit.backward()`. The map is `ReLU(A · mean_tokens(dlogit/dA))` over the 24³ tokens. See [L264-L277](gradcam_LP.py#L264-L277) and [`grad_cam`](gradcam_utils.py#L94).

