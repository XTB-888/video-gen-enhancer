#!/bin/bash
# GitHub Deployment Script
# ========================
# Automates repository creation and code push to GitHub
#
# Usage:
#   export GITHUB_TOKEN=your_token
#   export GITHUB_USERNAME=your_username
#   export REPO_NAME=ltx-avatar-enhancer
#   bash scripts/deploy_to_github.sh

set -e

# Configuration
GITHUB_USERNAME=${GITHUB_USERNAME:-"yourusername"}
REPO_NAME=${REPO_NAME:-"video-gen-enhancer"}
DESCRIPTION="Universal plugin-based framework for enhancing ANY video generation model with audio conditioning, fine-tuning, and deployment"
PRIVATE=${PRIVATE:-"false"}

echo "=========================================="
echo "  LTX Avatar Enhancer - GitHub Deployer"
echo "=========================================="
echo ""

# Check prerequisites
check_prerequisites() {
    echo "Checking prerequisites..."
    
    if ! command -v git &> /dev/null; then
        echo "Error: git is not installed"
        exit 1
    fi
    
    if ! command -v curl &> /dev/null; then
        echo "Error: curl is not installed"
        exit 1
    fi
    
    if [ -z "$GITHUB_TOKEN" ]; then
        echo "Warning: GITHUB_TOKEN not set"
        echo "You will need to manually create the repository"
        echo ""
        echo "To create a token:"
        echo "1. Go to https://github.com/settings/tokens"
        echo "2. Click 'Generate new token (classic)'"
        echo "3. Select 'repo' scope"
        echo "4. Copy the token and run: export GITHUB_TOKEN=your_token"
        echo ""
        read -p "Continue with manual setup? (y/n) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
        MANUAL_MODE=true
    else
        MANUAL_MODE=false
    fi
    
    echo "Prerequisites OK"
    echo ""
}

# Create repository on GitHub
create_repo() {
    if [ "$MANUAL_MODE" = true ]; then
        echo "Manual mode: Please create a repository at:"
        echo "https://github.com/new"
        echo ""
        echo "Repository name: $REPO_NAME"
        echo "Description: $DESCRIPTION"
        echo "Visibility: $([ "$PRIVATE" = "true" ] && echo 'Private' || echo 'Public')"
        echo ""
        read -p "Press Enter after creating the repository..."
        return
    fi
    
    echo "Creating GitHub repository..."
    
    RESPONSE=$(curl -s -X POST \
        -H "Authorization: token $GITHUB_TOKEN" \
        -H "Accept: application/vnd.github.v3+json" \
        https://api.github.com/user/repos \
        -d "{
            \"name\": \"$REPO_NAME\",
            \"description\": \"$DESCRIPTION\",
            \"private\": $PRIVATE,
            \"auto_init\": false
        }" 2>&1)
    
    if echo "$RESPONSE" | grep -q "created_at"; then
        echo "Repository created successfully!"
        echo "URL: https://github.com/$GITHUB_USERNAME/$REPO_NAME"
    elif echo "$RESPONSE" | grep -q "already exists"; then
        echo "Repository already exists, continuing..."
    else
        echo "Warning: Could not verify repository creation"
        echo "Response: $RESPONSE"
        read -p "Continue anyway? (y/n) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
    fi
    echo ""
}

# Configure git remote
setup_remote() {
    echo "Configuring git remote..."
    
    REMOTE_URL="https://github.com/$GITHUB_USERNAME/$REPO_NAME.git"
    
    # Remove existing remote if present
    git remote remove origin 2>/dev/null || true
    
    # Add new remote
    git remote add origin "$REMOTE_URL"
    
    echo "Remote configured: $REMOTE_URL"
    echo ""
}

# Push code
push_code() {
    echo "Pushing code to GitHub..."
    
    BRANCH=$(git branch --show-current)
    
    if [ "$MANUAL_MODE" = true ]; then
        git push -u origin "$BRANCH"
    else
        # Use token for authentication
        git push -u "https://$GITHUB_TOKEN@github.com/$GITHUB_USERNAME/$REPO_NAME.git" "$BRANCH"
    fi
    
    echo ""
    echo "Code pushed successfully!"
    echo ""
}

# Verify deployment
verify_deployment() {
    echo "Verifying deployment..."
    
    echo ""
    echo "Repository: https://github.com/$GITHUB_USERNAME/$REPO_NAME"
    echo ""
    echo "Files pushed:"
    git ls-tree -r --name-only HEAD | head -20
    
    TOTAL_FILES=$(git ls-tree -r --name-only HEAD | wc -l)
    echo ""
    echo "Total files: $TOTAL_FILES"
    echo ""
    
    echo "=========================================="
    echo "  Deployment Complete!"
    echo "=========================================="
    echo ""
    echo "Next steps:"
    echo "1. Visit https://github.com/$GITHUB_USERNAME/$REPO_NAME"
    echo "2. Add repository topics: ai, video-generation, digital-human, ltx"
    echo "3. Enable GitHub Actions if needed"
    echo "4. Set up branch protection rules"
    echo "5. Add collaborators"
    echo ""
}

# Main execution
main() {
    check_prerequisites
    create_repo
    setup_remote
    push_code
    verify_deployment
}

# Run if executed directly
if [ "${BASH_SOURCE[0]}" = "${0}" ]; then
    main
fi
