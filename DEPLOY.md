# GitHub Deployment Guide

This guide walks you through deploying the LTX Avatar Enhancer project to GitHub.

## Method 1: Automated Deployment (Recommended)

### Step 1: Create a GitHub Personal Access Token

1. Go to [GitHub Settings > Tokens](https://github.com/settings/tokens)
2. Click **"Generate new token (classic)"**
3. Give it a name: `LTX Avatar Deploy`
4. Select scopes: **repo** (full control of private repositories)
5. Click **Generate token**
6. **Copy the token immediately** (you won't see it again)

### Step 2: Run the Deployment Script

```bash
# Set your credentials
export GITHUB_TOKEN=ghp_your_token_here
export GITHUB_USERNAME=your_github_username
export REPO_NAME=ltx-avatar-enhancer

# Run the deployment script
bash scripts/deploy_to_github.sh
```

The script will:
- Verify prerequisites
- Create the GitHub repository
- Configure git remote
- Push all code
- Verify deployment

## Method 2: Manual Deployment

### Step 1: Create Repository on GitHub

1. Go to [github.com/new](https://github.com/new)
2. Enter repository name: `ltx-avatar-enhancer`
3. Add description: "Enhanced LTX 2.3 framework for high-fidelity audio-driven digital human generation"
4. Choose visibility: Public or Private
5. **Do NOT initialize with README** (we already have one)
6. Click **Create repository**

### Step 2: Push Local Code

```bash
# Navigate to project directory
cd /workspace/ltx-avatar-enhancer

# Add GitHub remote (replace with your username)
git remote add origin https://github.com/YOUR_USERNAME/ltx-avatar-enhancer.git

# Push code to main branch
git branch -M main
git push -u origin main
```

### Step 3: Verify

Visit `https://github.com/YOUR_USERNAME/ltx-avatar-enhancer` to confirm all files are uploaded.

## Post-Deployment Setup

### 1. Add Repository Topics

Go to repository page > click gear icon next to "About" > add topics:
- `ai`
- `video-generation`
- `digital-human`
- `ltx`
- `diffusion-model`
- `audio-driven`
- `whisper`
- `comfyui`

### 2. Enable GitHub Actions (Optional)

Create `.github/workflows/ci.yml` for automated testing:

```yaml
name: CI

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.10'
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      - name: Run tests
        run: |
          pytest tests/ || true
```

### 3. Set Up Branch Protection

1. Go to Settings > Branches
2. Add rule for `main` branch:
   - Require pull request reviews
   - Require status checks to pass
   - Restrict pushes that create files larger than 100MB

### 4. Add LICENSE Badge to README

Add this badge markdown near the top of README.md:

```markdown
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
```

### 5. Create Release Tags

After initial deployment:

```bash
# Tag version 0.1.0
git tag -a v0.1.0 -m "Initial release: Core framework"
git push origin v0.1.0
```

## Troubleshooting

### Authentication Issues

If you get 403 errors, update your remote URL with token:

```bash
git remote set-url origin https://YOUR_TOKEN@github.com/YOUR_USERNAME/ltx-avatar-enhancer.git
```

### Large Files

If you have large model files, use [Git LFS](https://git-lfs.github.com/):

```bash
# Install Git LFS
git lfs install

# Track large files
git lfs track "*.pt"
git lfs track "*.pth"
git lfs track "*.safetensors"

# Commit and push
git add .gitattributes
git commit -m "Track large files with LFS"
git push
```

### Repository Already Exists

If the repository already exists, the script will detect it and continue. If you want to start fresh:

```bash
# Delete existing remote
git remote remove origin

# Follow manual deployment steps
```

## Next Steps After Deployment

1. **Share the repository** with your team
2. **Set up issues** for bug tracking and feature requests
3. **Enable discussions** for community Q&A
4. **Add collaborators** in Settings > Manage access
5. **Configure GitHub Pages** for documentation hosting (optional)

## Repository URL

After deployment, your repository will be at:

```
https://github.com/YOUR_USERNAME/ltx-avatar-enhancer
```

---

**Need help?** Open an issue in the repository or check the [GitHub Docs](https://docs.github.com/).
