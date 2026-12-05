# DSC180 Capstone

Pain Axis Reproduction and Activation Steering

UC San Diego | DSC 180A/B Capstone | 2026–2027

Team Members: Terence Zhang, Alexander Kuo

Advisors: Misha Belkin, Tianhao Wang


## Project Overview:

This project reproduces and extends methods from The Pain Axis: LLMs Represent Self-Directed Harm and Act on It. We investigate whether large language models encode pain-related representations in their internal activations and whether activation steering can influence model behavior.

Our work focuses on extracting pain-related steering directions using Difference-in-Means (DiM) and investigating Recursive Feature Machines (RFM) as an alternative method.

Original implementation: https://github.com/valen-research/Pain-axis


## Methodology:

Our initial experiments use Qwen2.5-1.5B-Instruct on UCSD DSMLP.

We extract final-token and mean-token hidden activations across all 28 transformer layers using first-person and third-person prompts from the original paper's datasets. Pain directions are constructed using PCA-denoised Difference-in-Means and evaluated through five-fold cross-validation grouped by sentence set. We also implement activation steering by modifying the model's hidden representations during generation. Other pain directions were built using RFMs and evaluated the same way. They were steered with the same method as DiM, and the resulting AUCs were compared and analyzed.

## Reproducing this Experiment:

1. Clone the repo and `cd` into it. Run the commands below from the folder that contains `environment.yml` and `requirements.txt`.

2. Create the environment:
   ```bash
   conda env create -f environment.yml
   ```
3. Activate it:
   ```bash
   conda activate pain-axis-reproduction
   ```
4. Clone the original repo (https://github.com/valen-research/Pain-axis) so it is a sibling directory of this repo.

5. Scripts can be found in `scripts/`, which will write in `results/`. Run scripts in the root directory of this repo.

## AI Use Statement:

Claude was used to assist with code development, debugging, troubleshooting technical issues, and documentation. All experiments were conducted and results evaluated by the project team.

## References

Beaglehole, Daniel, Adityanarayanan Radhakrishnan, Enric Boix-Adserà, and Mikhail Belkin. 2025. "Toward universal steering and monitoring of AI models."

Bianco, Francesca, and Derek Shiller. 2026. "Beyond Behavioural Trade-Offs: Mechanistic Tracing of Pain-Pleasure Decisions in an LLM."

Keeling, Geoff, Winnie Street, Martyna Stachaczyk, Daria Zakharova, Iulia M. Comsa, Anastasiya Sakovych, Isabella Logothetis, Zejia Zhang, Blaise Agüera y Arcas, and Jonathan Birch. 2024. "Can LLMs make trade-offs involving stipulated pain and pleasure states?."

Lee, Bruce W., Inkit Padhi, Karthikeyan Natesan Ramamurthy, Erik Miehling, Pierre Dognin, Manish Nagireddy, and Amit Dhurandhar. 2025. "Programming Refusal with Conditional Activation Steering."

Panickssery, Nina, Nick Gabrieli, Julian Schulz, Meg Tong, Evan Hubinger, and Alexander Matt Turner. 2024. "Steering Llama 2 via Contrastive Activation Addition."

Radhakrishnan, Adityanarayanan, Daniel Beaglehole, Parthe Pandit, and Mikhail Belkin. 2023. "Mechanism of feature learning in deep fully connected networks and kernel machines that recursively learn features."

Reichman, Benjamin, Adar Avsian, Samuel Webster, and Larry Heck. 2026. "Emotion is Not Just a Label: Latent Emotional Factors in LLM Processing."

Tagliabue, Valen, Leonard Dung, and Cameron Berg. 2026. "The Pain Axis: LLMs Represent Self-Directed Harm and Act on It."

Turner, Alexander Matt, Lisa Thiergart, Gavin Leech, David Udell, Juan J. Vazquez, Ulisse Mini, and Monte MacDiarmid. 2024. "Steering Language Models With Activation Engineering."

Zhao, Daniel, Daniel Beaglehole, Taylor Berg-Kirkpatrick, Julian McAuley, and Zachary Novack. 2026. "Steering Autoregressive Music Generation with Recursive Feature Machines."
