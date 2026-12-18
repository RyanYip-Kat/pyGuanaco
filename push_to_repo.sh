#!/bin/bash
# ============================================================
# 将项目变动提交并推送到 GitHub 指定分支
# 特性：
#   - 通过 git remote set-url 配置远程地址
#   - 推送前展示相较上一版本的变动明细
#   - 暂存区无新变动时跳过 commit（但不中止，继续推送已有本地提交）
#   - 远程领先时自动 pull --rebase；冲突时中止并给出处理指引
#   - 兼容首次提交、远程分支不存在、无共同祖先等情形
#
# 用法：bash push_to_repo.sh ["提交说明"]
# 示例：bash push_to_repo.sh "更新脚本"
# ============================================================

REPO_URL="ssh://ssh.github.com:443/RyanYip-Kat/pyGuanaco.git"
REMOTE="origin"
BRANCH="main"
COMMIT_MSG="${1:-更新项目脚本}"

# 若脚本不在项目根目录，取消注释并指向项目目录
# cd /path/to/pyGuanaco

# ---------- 1. 确保是 git 仓库 ----------
if [ ! -d ".git" ]; then
    echo ">>> 未检测到 .git，正在初始化仓库..."
    git init || { echo "git init 失败"; exit 1; }
fi

# ---------- 2. 通过 set-url 配置 remote ----------
if git remote get-url "$REMOTE" >/dev/null 2>&1; then
    echo ">>> 已存在 remote [$REMOTE]，set-url 更新为：$REPO_URL"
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
echo ">>> 工作区状态 (git status --short)："
git status --short

if git rev-parse --verify HEAD >/dev/null 2>&1; then
    echo ""
    echo ">>> 相对上次提交 HEAD 的差异统计："
    git diff --stat HEAD

    echo ""
    echo ">>> 详细差异（前 200 行）："
    { git diff HEAD || true; } | head -n 200
else
    echo ""
    echo ">>> 首次提交，无历史版本可比对。"
fi

echo ""
echo ">>> 未跟踪的新文件："
git ls-files --others --exclude-standard || true
echo "=============================================="

# ---------- 5. 二次确认 ----------
read -r -p "确认将以上变动提交并推送到 [$REMOTE/$BRANCH]？[y/N] " confirm
if [[ ! "$confirm" =~ ^[Yy]$ ]]; then
    echo "已取消。"
    exit 0
fi

# ---------- 6. add / commit（暂存区为空则跳过 commit，但继续） ----------
git add -A || exit 1

if git diff --cached --quiet; then
    echo ">>> 暂存区没有新变动，跳过 commit，继续检查推送..."
else
    git commit -m "$COMMIT_MSG" || { echo "commit 失败"; exit 1; }
fi

# ---------- 7. fetch 远程，必要时 rebase ----------
echo ">>> 检查远程是否有本地没有的提交..."
if git fetch "$REMOTE" "$BRANCH" 2>/dev/null; then
    if git rev-parse --verify "$REMOTE/$BRANCH" >/dev/null 2>&1; then
        REMOTE_AHEAD=$(git log --oneline HEAD.."$REMOTE/$BRANCH" 2>/dev/null | wc -l | tr -d ' ')
        if [ "${REMOTE_AHEAD:-0}" -gt 0 ]; then
            echo ">>> 远程领先 $REMOTE_AHEAD 个提交："
            git log --oneline HEAD.."$REMOTE/$BRANCH"
            echo ">>> 执行 pull --rebase 将本地提交变基到远程之上..."
            if ! git pull --rebase --allow-unrelated-histories "$REMOTE" "$BRANCH"; then
                echo ""
                echo "!!! rebase 出现冲突，请手动处理："
                echo "    1) 编辑冲突文件并保存"
                echo "    2) git add -A"
                echo "    3) git rebase --continue"
                echo "    4) 重新运行本脚本完成推送"
                echo "    放弃本次 rebase：git rebase --abort"
                exit 1
            fi
        else
            echo ">>> 远程没有本地缺少的提交。"
        fi
    else
        echo ">>> 远程尚无 $BRANCH 分支，将作为首次推送。"
    fi
else
    echo ">>> fetch 未取到远程分支（可能远程为空或首次推送），跳过 rebase 检查。"
fi

# ---------- 8. 判断是否需要推送 ----------
if git rev-parse --verify "$REMOTE/$BRANCH" >/dev/null 2>&1; then
    LOCAL_AHEAD=$(git log --oneline "$REMOTE/$BRANCH"..HEAD 2>/dev/null | wc -l | tr -d ' ')
    if [ "${LOCAL_AHEAD:-0}" -eq 0 ]; then
        echo ">>> 本地与远程一致，无需推送。"
        exit 0
    fi
    echo ">>> 本地领先远程 $LOCAL_AHEAD 个提交，准备推送："
    git log --oneline "$REMOTE/$BRANCH"..HEAD
else
    echo ">>> 首次推送本地提交到远程。"
    git log --oneline -n 10 2>/dev/null || true
fi

# ---------- 9. push ----------
echo ">>> 推送到 $REMOTE/$BRANCH ..."
if ! git push -u "$REMOTE" "$BRANCH"; then
    echo ""
    echo "!!! 推送失败。常见原因与处理："
    echo "    - 权限/认证：确认 SSH key 已添加到 GitHub（ssh -T git@ssh.github.com -p 443）"
    echo "    - 远程又被更新：重新运行本脚本，会自动 fetch + rebase"
    echo "    - 非快进且不想保留本地提交：慎用 git push --force-with-lease $REMOTE $BRANCH"
    exit 1
fi

echo ">>> 提交完成：$REPO_URL (分支 $BRANCH)"
