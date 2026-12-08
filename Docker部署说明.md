# Docker 部署说明（仅命令行）

## 这个镜像能做什么、不能做什么

| | 说明 |
|---|---|
| ✅ 能 | 批量处理数据（`python -m sonar.cli`）、出三栏图、写 Excel 输出报告、数量核对 |
| ❌ 不能 | 图形界面（`3-处理系统.bat`）、人工复核窗口（`2-人工复核.bat`） |

原因：这两个功能基于 tkinter，需要桌面环境。容器里没有显示器，强行要界面得装 X server，成本远高于直接在 Windows 上双击 bat。

**结论**：容器用来「扔到服务器上无人值守跑批」，桌面端继续用那三个 bat，两者共用同一套 `sonar/` 源码和同一套缓存格式。

---

## 一、构建

在**项目根目录**（有 `Dockerfile` 的这一层）执行：

```bash
docker build -t sonar-cli .
```

首次构建约 3~5 分钟，镜像约 600MB（Python + numpy/scipy/matplotlib + 中文字体）。

---

## 二、跑一批数据

把数据目录挂到容器的 `/data`：

```bash
docker run --rm -v /home/你的数据:/data sonar-cli
```

结果写在宿主机上、数据目录旁边的 `输出_xxx` 文件夹里，图和输出报告都在。

### 换成 Windows 路径（PowerShell）

```powershell
docker run --rm -v D:\声呐数据:/data sonar-cli
```

> Docker Desktop 需要先在 Settings → Resources → File sharing 里把这个盘加进共享列表，否则挂载会是空目录。

### 指定输出目录

```bash
docker run --rm -v /home/你的数据:/data sonar-cli /data --out /data/结果
```

### 强制重算（跳过缓存）

```bash
docker run --rm -v /home/你的数据:/data sonar-cli /data --force
```

### 不看缓存、也不写缓存

```bash
docker run --rm -v /home/你的数据:/data sonar-cli /data --no-cache
```

---

## 三、注意的三个地方

### 1. 写文件的权限

镜像里用非 root 用户（uid 1000）运行。如果宿主机上那个数据目录属于别的用户，容器会报 `Permission denied`。两种解法：

```bash
# 用当前用户的 uid/gid 覆盖容器内的用户
docker run --rm -v /home/你的数据:/data --user $(id -u):$(id -g) sonar-cli

# 或者先把目录权限放开
sudo chown -R 1000:1000 /home/你的数据
```

### 2. 中文字体

`sonar/viz/render.py` 里的字体是按平台依次回退的：

```
SimHei（Windows）→ 微软雅黑 → 苹方（macOS）→ Noto Sans CJK → 文泉驿 → DejaVu Sans
```

镜像里装的是 **文泉驿正黑**（`fonts-wqy-zenhei`）。如果哪天改 Dockerfile 把这一行删了，图上所有中文会变成方框——这不是乱码，是缺字体。

### 3. Python 版本

镜像用 `python:3.12-slim`，桌面端实测环境是 3.14.10。算法结果不受影响（同一套 numpy/scipy，判据是 85%/50% 这类粗粒度阈值），但如果要做逐字节比对，请在容器里也跑一遍基线。

---

## 四、和桌面端的对应关系

| 桌面端 | 容器里 |
|---|---|
| `1-运行.bat` 单批出图 | `docker run -v 数据:/data sonar-cli /data/某个.npz` |
| `3-处理系统.bat` 批量 | `docker run -v 数据:/data sonar-cli` |
| `2-人工复核.bat` | **没有对应**，回到 Windows 做 |

两边共用的东西：`sonar/` 源码、`.sonar_cache` 缓存格式、参数指纹规则。所以在容器里算过的数据，拷回 Windows 再跑会命中缓存（前提是数据路径和 mtime 没变，Windows 与 Linux 的路径不同，实际上不会命中——这是缓存设计的正常表现）。

---

## 五、不想用 Docker 的话

只想要「同事电脑双击就能用」，Docker 不是最优解。更轻的做法是在项目里补一个 `requirements.txt`（已有）+ 一个一键装依赖的 bat，同事装一次 Python 即可。打包成 exe 也能做到免装 Python，但体积 300MB 起，且只能 Windows。
