# COLIPRI: Grad-CAM of the challenge linear probe

Every change is marked `# GRAD-CAM`. gradcam_LP.py adapted from extract_features_lp.py.

- **Logits:** the logit `w · emb + b` of the linear probe, computed on your 864-d `amax` feature in [`extract_features`](gradcam_LP.py#L133-L143). The probe is loaded by [`load_probe`](gradcam_utils.py#L21) and applied by [`probe_logit`](gradcam_utils.py#L44).
- **Layer:** `final_out`, the output of `eva.norm`, which is the token tensor your feature pools. `blockK` gives `blocks[K].norm1` instead. See [L228-L235](gradcam_LP.py#L228-L235).
- **Grad-CAM:** the input volume is the only autograd leaf, and the script runs one `logit.backward()`. The map is `ReLU(A · mean_tokens(dlogit/dA))` over the 24³ tokens. See [L264-L277](gradcam_LP.py#L264-L277) and [`grad_cam`](gradcam_utils.py#L94).

