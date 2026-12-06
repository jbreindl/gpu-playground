# What is this repo
I'm reading through the book Programming Massively Parallel Processors (5th edition). This repo is where I'm playing with the example code and doing the exercises

# Running on Google Colab
You can edit kernels locally and run/benchmark them on a Colab GPU (T4, L4, A100, etc.) without local CUDA hardware:

1. Open `colab.ipynb` in Google Colab (via **File → Open notebook → GitHub**, or upload `colab.ipynb`).
2. Select a GPU runtime (**Runtime → Change runtime type → GPU**).
3. Set `REPO_URL` in cell 1 and run it once. *(For private GitHub repos, add a `GITHUB_TOKEN` secret in Colab's Secrets sidebar.)*
4. Run cell 2 to launch the interactive kernel explorer. After editing `.cu` / `test.py` files locally and pushing, click **Pull & Rebuild**.

# Note on AI use
I have used AI and Agents in a tutoring fashion. The kernels are handwritten by me. For details, refer to AGENTS.md.
