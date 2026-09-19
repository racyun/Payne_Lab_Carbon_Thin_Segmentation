# Payne Lab: Carbonate Petropgraphy Semantic Segmentation

We are currently developing AI for semantic segmentation of carbonate thin section, supporting paleobiology and mass-extinction research. We are deploying four models across labeled and unlabeled high-resolution petrographic datasets from the Cretaceous and the Permian–Triassic, with two manuscripts in preparation.

This repository contains a representative sample of our work thus far, organized around two core components:

1) **Model training pipeline.**
The training pipeline for one of the four models, featuring a novel use of a Swin Transformer backbone as a framework for hierarchical feature learning.
   
2) **Automated labeling and mask refinement.**
Due to the dense, information-rich nature of the images, as well as scarcity of labels, a large part of our work focuses on automated training-data labeling. This section includes scripts for an automated labeling scheme designed to improve the quality of our limited ground-truth annotations, along with relabeling utilities and side-by-side visualizations of the original versus refined masks.
