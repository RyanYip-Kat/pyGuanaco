#!/bin/bash
# ============================================================
# 将项目当前变动提交到 GitHub 指定分支
# 用法：bash push_to_repo.sh ["提交说明"]
# 示例：bash push_to_repo.sh "更新脚本"
# ============================================================

REPO_URL="https://github.com/RyanYip-Kat/pyGuanaco.git"
REMOTE="origin"
BRANCH="main"
COMMIT_MSG="${1:-更新项目脚本}"

# 若脚本不在项目根目录，请取消下一行注释并指向你的项目目录
# cd /path/to/pyGuanaco

# ---------- 1. 确保是 git 仓库 ----------
if [ ! -d ".git" ]; then
    echo ">>> 未检测到 .git，正在初始化仓库..."
    git init || { echo "git init 失败"; exit 1; }
fi

# ---------- 2. 通过 set-url 配置/更新 remote ----------
if git remote get-url "$REMOTE" >/dev/null 2>&1; then
    echo ">>> 已存在 remote [$REMOTE]，执行 set-url 更新为：$REPO_URL"
    git remote set-url "$REMOTE" "$REPO_URL" || { echo "set-url 失败"; exit 1; }
else
    echo ">>> 添加 remote [$REMOTE] -> $REPO_URL"
    git remote add "$REMOTE" "$REPO_URL" || { echo "remote add 失败"; exit 1; }
fi

# ---------- 3. 确保在 main 分支 ----------
CURRENT_BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)
if [ "$CURRENT_BRANCH" != "$BRANCH" ]; then
    if git show-ref --verify --quiet "refs/heads/$BRANCH"; then
        echo ">>> 切换到分支 $BRANCH"
        git checkout "$BRANCH" || exit 1
    else
        echo ">>> 创建并切换到分支 $BRANCH"
        git checkout -b "$BRANCH" || exit 1
    fi
fi

# ---------- 4. 展示相较上一版本的变动 ----------
echo ""
echo "================== 变动概览 =================="
echo ">>> 工作区状态 (git status)："
git status --short

echo ""
if git rev-parse --verify HEAD >/dev/null 2>&1; then
    echo ">>> 相对上次提交 HEAD 的差异统计："
    git diff --stat HEAD

    echo ""
    echo ">>> 已跟踪文件的详细差异（前 200 行）："
    { git diff HEAD || true; } | head -n 200

    echo ""
    echo ">>> 未跟踪的新文件："
    git ls-files --others --exclude-standard || true
else
    echo ">>> 这是首次提交，没有历史版本可供比对。"
    echo ">>> 即将纳入提交的文件："
    git ls-files --others --exclude-standard || true
fi
echo "=============================================="
echo ""

# ---------- 5. 二次确认 ----------
read -r -p "确认将以上变动提交并推送到 [$REMOTE/$BRANCH]？[y/N] " confirm
if [[ ! "$confirm" =~ ^[Yy]$ ]]; then
    echo "已取消。"
    exit 0
fi

# ---------- 6. add / commit / push ----------
git add -A || exit 1

if git diff --cached --quiet; then
    echo ">>> 暂存区没有变动，无需提交。"
    exit 0
fi

git commit -m "$COMMIT_MSG" || exit 1

echo ">>> 推送到 $REMOTE/$BRANCH ..."
git push -u "$REMOTE" "$BRANCH" || { echo "推送失败，请检查网络/权限"; exit 1; }

echo ">>> 提交完成：$REPO_URL (分支 $BRANCH)"
