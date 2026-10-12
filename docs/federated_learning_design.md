# Federated Learning Design Document (Phase 9 Prototype)

## Overview
As the computer vision system scales across multiple novel construction sites, centralizing all video feeds for training becomes constrained by bandwidth, latency, and privacy policies. **Federated Learning (FL)** offers a decentralized solution where edge devices (e.g., onsite servers) fine-tune a local YOLO model using pseudo-labeled and human-reviewed data, and only the *model weight updates* (deltas) are transmitted back to the central server.

## Architecture
1. **Edge Nodes:** Each construction site runs the Phase 9 auto-finetuning loop locally. When the local mAP50 improves on site-specific holdout data, the local model is staged for upload.
2. **Central Aggregator:** A central server receives weight updates from $N$ edge nodes.
3. **Aggregation Strategy:** The server applies **Federated Averaging (FedAvg)** to combine the local weights into a new global model.
   $W_{global} = \sum_{i=1}^{N} \frac{n_i}{N} W_i$ 
   (where $n_i$ is the number of samples processed by node $i$).
4. **Distribution:** The new global model is pushed back to the edge nodes, acting as the new base model for the next round of local training.

## Tradeoffs
* **Bandwidth vs. Compute:** Transmitting model weights (~25MB for YOLOv8n) is significantly cheaper and more reliable than streaming terabytes of uncompressed 4K video to a central server. However, it requires edge hardware capable of running PyTorch training loops.
* **Privacy:** Since raw video frames never leave the site (only abstract model weights are transmitted), this architecture natively complies with strict client privacy and data residency requirements.
* **Non-IID Data:** Different sites have different lighting, PPE colors, and environments (Non-Independent and Identically Distributed data). FedAvg can sometimes cause "catastrophic forgetting" or performance degradation if one site's domain heavily skews the global model.

## Why it is Out-of-Scope for this Prototype
Implementing a true FL system requires robust networking infrastructure, secure client-server mutual TLS authentication, asynchronous weight aggregation handling (since sites will upload at different times), and conflict resolution. For this prototype, the focus is entirely on proving the continuous learning loop locally via active learning and auto-finetuning. FL will be revisited when the system is deployed to multi-tenant environments.
