# Project Submission

* **Student Name:** Naira Campos
* **Repository URL:** [https://github.com/naiiiiiiiiiii/MILK10k-Lesion-Classification.git]

# MILK10k Official Leaderboard Submission Guide

### Step 1: Download Official Test Files
1. Log in to [challenge.isic-archive.com](https://challenge.isic-archive.com/landing/milk10k) [37].
2. Download `MILK10k_Test_Input.zip` (958 images, 479 blind test lesions) and `MILK10k_Test_Metadata.csv` [37].
3. Unzip `MILK10k_Test_Input` into the root directory of your repository [37].

### Step 2: Generate Submission File
Run the automated pipeline script:
```bash
python3 m5_final/make_submission.py