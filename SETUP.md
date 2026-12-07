# Environment Setup

This guide recreates the Python environment for the tether current simulations (IRI ionosphere models, plotting and 3D visualisation) on **macOS (Intel and Apple Silicon)**, **Windows 10 / 11**, and **Linux (Ubuntu)**.

The approach is the same everywhere: **Miniforge (conda-forge) + one environment named `tether` + `pip install -r requirements_noversions.txt`**. Using the same Python version and the same tool on every machine is what keeps results consistent across computers.

---

## 0. Quick start (TL;DR)

```bash
# 1. Install Miniforge (see your OS section below), then open a NEW terminal
# 2. Create the environment
conda create -n tether python=3.11 gfortran cmake ninja pkg-config hdf5 libnetcdf git -c conda-forge
conda activate tether

# 3. Get the project and install dependencies
git clone https://github.com/reeby123/tether-current-simulations-austronauts.git
cd tether-current-simulations-austronauts
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements_noversions.txt

# 4. Verify
python -c "import numpy, scipy, pandas, astropy, matplotlib, netCDF4, iricore, PyIRI, geomaglib, pymap3d, vispy; from PyQt5 import QtWidgets; print('All imports OK')"
```

Windows users: the `gfortran` package in the `conda create` line is not available the same way on native Windows. Follow section 3 instead.

---

## 1. What the project needs

`requirements_noversions.txt` contains:

| Purpose | Packages |
|---|---|
| IRI / ionosphere / geomagnetic | `iricore`, `PyIRI`, `geomaglib`, `wmm-calculator`, `pymap3d`, `fortranformat` |
| Science stack | `numpy`, `scipy`, `pandas`, `astropy`, `astropy-iers-data`, `netCDF4`, `cftime`, `pyerfa`, `opt_einsum` |
| Plotting / GUI / 3D | `matplotlib`, `PyQt5`, `PyQt5-Qt5`, `PyQt5_sip`, `vispy`, `freetype-py`, `hsluv` |
| Utilities | `certifi`, `packaging`, `python-dateutil`, `PyYAML`, `six`, `pillow`, and similar |

Notes:
- `PyIRI` is listed twice. This is harmless.
- IRI is Fortran-based. On some platforms `iricore` installs from a prebuilt wheel. On others `pip` has to compile it, which requires a Fortran compiler (`gfortran`), CMake and a C compiler.
- The file has no version numbers. Once your install works, freeze versions (section 7).

---

## 2. macOS (Intel and Apple Silicon)

> **Do not use Homebrew unless you have to.** Current Homebrew supports Apple Silicon only, and the installer will fail on Intel Macs. Miniforge works on both and supplies the compilers and libraries Homebrew would have.

### 2.1 Check your Mac

```bash
uname -m
sysctl -n machdep.cpu.brand_string
sw_vers
```

| `uname -m` result | Meaning | Installer file |
|---|---|---|
| `x86_64` and CPU says Intel | Intel Mac | `Miniforge3-MacOSX-x86_64.sh` |
| `arm64` | Apple Silicon (M1/M2/M3/M4) | `Miniforge3-MacOSX-arm64.sh` |
| `x86_64` but CPU says Apple M-series | Terminal is running under Rosetta | Fix first: Finder > Applications > Utilities > right-click Terminal > Get Info > untick "Open using Rosetta", then reopen Terminal |

### 2.2 Install Command Line Tools (provides `git`, compilers)

```bash
xcode-select --install
```

Click **Install** in the popup. If it says they are already installed, continue.

### 2.3 Install Miniforge

Download and run the installer that matches your chip automatically:

```bash
cd ~/Downloads
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-$(uname -m).sh"
ls -lh ~/Downloads/Miniforge3-MacOSX-*.sh      # should be roughly 50-100 MB
bash ~/Downloads/Miniforge3-MacOSX-$(uname -m).sh
```

- Press Enter through the licence, type `yes`.
- Accept the default install location.
- Answer `yes` when asked to initialise conda.
- **Quit Terminal completely (Cmd+Q) and reopen it.** The prompt should start with `(base)`.

```bash
conda --version
```

### 2.4 Create the environment

```bash
conda create -n tether python=3.11 gfortran cmake ninja pkg-config hdf5 libnetcdf git -c conda-forge
conda activate tether
```

### 2.5 Get the project and install dependencies

```bash
mkdir -p ~/projects && cd ~/projects
git clone https://github.com/reeby123/tether-current-simulations-austronauts.git
cd tether-current-simulations-austronauts
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements_noversions.txt
```

### 2.6 macOS-specific notes

- **Apple Silicon and PyQt5:** if `pip install PyQt5` fails, run `conda install -c conda-forge pyqt=5` first, then rerun `pip install -r requirements_noversions.txt` (already-satisfied packages are skipped).
- **`iricore` build fails:** make sure the `tether` environment is active so conda's `gfortran` is used, and that Command Line Tools are installed.
- **Terminal shows `quote>`:** a stray quote character was typed. Press **Ctrl+C** to return to a normal prompt.
- **Remove a broken Homebrew line** if you added one earlier:
  ```bash
  sed -i '' '/usr\/local\/bin\/brew shellenv/d' ~/.zprofile
  ```

---

## 3. Windows 10 and Windows 11

There are two routes. **Route A (native)** is simplest if it works. **Route B (WSL2)** gives you a real Ubuntu environment and is the most reliable route when something has to be compiled.

> Windows 10 reached end of support in October 2025. It still works for this project, but keep Windows updated as far as you can, since WSL2 and its graphics support depend on recent updates.

### Route A: Native Windows (Miniforge)

**A1. Install Git for Windows**
Download from <https://git-scm.com/download/win> and install with the defaults. This also provides Git Bash.

**A2. Install Miniforge**
Download `Miniforge3-Windows-x86_64.exe` from <https://github.com/conda-forge/miniforge/releases/latest> and run it.
- Install "Just Me".
- Accept the default location.
- Open **Miniforge Prompt** from the Start menu for all commands below (do not use plain Command Prompt).

**A3. Create the environment**

```bat
conda create -n tether python=3.11 cmake ninja hdf5 libnetcdf git -c conda-forge
conda activate tether
```

(`gfortran` is not included here because the conda Fortran compiler setup on native Windows is more involved. See "If `iricore` needs compiling" below.)

**A4. Get the project and install dependencies**

```bat
mkdir %USERPROFILE%\projects
cd %USERPROFILE%\projects
git clone https://github.com/reeby123/tether-current-simulations-austronauts.git
cd tether-current-simulations-austronauts
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements_noversions.txt
```

**A5. Verify**

```bat
python -c "import numpy, scipy, pandas, astropy, matplotlib, netCDF4, iricore, PyIRI, geomaglib, pymap3d, vispy; from PyQt5 import QtWidgets; print('All imports OK')"
```

**If `iricore` needs compiling and fails on native Windows:** use Route B below. Building Fortran code natively on Windows requires a separate toolchain (MSYS2/MinGW or Intel oneAPI) and is the most common source of problems. WSL2 avoids it entirely.

**Windows-specific tips**
- Use `pathlib.Path` or forward slashes in code instead of hard-coded `C:\...` paths.
- Keep line endings as LF in the repo: `git config --global core.autocrlf input`.
- If PowerShell blocks scripts, use Miniforge Prompt instead.

### Route B: WSL2 (Ubuntu on Windows)

This is the closest match to a Linux machine and works on both Windows 10 and 11.

**B1. Install WSL2** (PowerShell as Administrator):

```powershell
wsl --install -d Ubuntu-24.04
```

Reboot if asked, then create your Linux username and password when Ubuntu first opens.

- **Windows 11:** GUI windows (Qt, vispy) work automatically through WSLg.
- **Windows 10:** GUI support through WSLg requires a recent Windows 10 build with WSL fully updated (`wsl --update`). If windows do not appear, update Windows, or run plots to files instead of on screen.

**B2. Follow the Linux instructions in section 4** inside the Ubuntu terminal.

**B3. Keep the project inside the Linux filesystem** (`~/projects`), not under `/mnt/c/...`. It is much faster and avoids permission issues.

---

## 4. Linux (Ubuntu 22.04 / 24.04, also used inside WSL2)

### 4.1 Update and install system packages

```bash
sudo apt update && sudo apt full-upgrade -y
sudo apt install -y \
  build-essential gfortran cmake ninja-build pkg-config git curl wget \
  libhdf5-dev libnetcdf-dev \
  libgl1 libegl1 libglu1-mesa libxkbcommon-x11-0 \
  libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 \
  libxcb-xinerama0 libxcb-cursor0 libdbus-1-3 libfontconfig1
```

What these are for:
- `build-essential`, `gfortran`, `cmake`, `ninja-build`: compiling IRI's Fortran code.
- `libhdf5-dev`, `libnetcdf-dev`: used by `netCDF4` if it has to build from source.
- `libgl1`, `libegl1`, `libglu1-mesa`: OpenGL for `vispy`.
- `libxcb-*`, `libxkbcommon-x11-0`: Qt's window-system plugin for `PyQt5`. Without them you get *"could not load the Qt platform plugin xcb"*.

### 4.2 Install Miniforge

```bash
cd ~
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
bash Miniforge3-Linux-$(uname -m).sh
```

Accept the defaults, answer `yes` to initialising conda, then close and reopen the terminal. (`uname -m` gives `x86_64` or `aarch64`, matching the installer names.)

### 4.3 Create the environment, get the project, install

```bash
conda create -n tether python=3.11 gfortran cmake ninja pkg-config hdf5 libnetcdf git -c conda-forge
conda activate tether

mkdir -p ~/projects && cd ~/projects
git clone https://github.com/reeby123/tether-current-simulations-austronauts.git
cd tether-current-simulations-austronauts
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements_noversions.txt
```

### 4.4 Alternative: plain `venv` instead of conda

If you prefer not to use conda on Linux:

```bash
sudo apt install -y python3 python3-venv python3-pip python3-dev
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements_noversions.txt
```

Ubuntu 24.04 blocks system-wide `pip install` (the `externally-managed-environment` error), so a venv or conda environment is always required.

### 4.5 Installing Ubuntu itself (if starting from nothing)

1. Download **Ubuntu 24.04 LTS** from <https://ubuntu.com/download/desktop>.
2. Create a bootable USB (8 GB or more) with balenaEtcher or Rufus.
3. Boot from the USB (boot-menu key is usually F12, F10, F2 or Esc), choose *Install Ubuntu*, and tick *Install third-party software*.
4. Choose *Erase disk* or an alongside/manual install for dual-boot (at least 40 GB).
5. Reboot and run the `apt` commands in 4.1.

On a Mac or any machine where you want Ubuntu in a window, a virtual machine (UTM on macOS, VirtualBox/VMware on Windows) works. Use the **x86_64** ISO on Intel machines and the **ARM64** ISO on Apple Silicon, and enable 3D acceleration if offered.

---

## 5. Verify the installation (all platforms)

With the `tether` environment active:

```bash
python - <<'EOF'
import numpy, scipy, pandas, astropy, matplotlib, netCDF4
import iricore, PyIRI, geomaglib, pymap3d, vispy
from PyQt5 import QtWidgets
print("All imports OK")
EOF
```

On Windows Miniforge Prompt, use the one-line `python -c "..."` form shown in section 3, since heredocs (`<<'EOF'`) are not supported there.

GUI check (a plot window should open):

```bash
python -c "import matplotlib; matplotlib.use('Qt5Agg'); import matplotlib.pyplot as plt; plt.plot([1,2,3]); plt.show()"
```

---

## 6. Everyday use

Each time you open a new terminal:

```bash
conda activate tether
cd ~/projects/tether-current-simulations-austronauts      # Windows: cd %USERPROFILE%\projects\tether-current-simulations-austronauts
python <script_name>.py
```

Check the repository README for the main entry-point script. The first run of `iricore` or `PyIRI` may download or build coefficient files, so allow extra time.

---

## 7. Keeping every machine identical

Because `requirements_noversions.txt` has no versions, two machines installed months apart can differ. Once an install works:

```bash
pip freeze > requirements_pinned.txt
```

Commit `requirements_pinned.txt`, then on other machines run:

```bash
pip install -r requirements_pinned.txt
```

Pinned files may contain platform-specific wheels. If one line fails on a different OS or chip, loosen just that line (remove its version) and retry. For a more portable record, you can also export the conda environment:

```bash
conda env export --no-builds > environment.yml
```

Rules of thumb for consistency:
- Use the **same Python version (3.11)** on every machine.
- Use the **same environment name (`tether`)**.
- Always run scripts from the repository root.

---

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `No such file or directory` when running the Miniforge `.sh` | Installer was never downloaded | Re-run the `curl` download command and check with `ls -lh` |
| `conda: command not found` | Terminal not restarted after install | Fully quit and reopen the terminal; on Windows use **Miniforge Prompt** |
| `quote>` prompt on macOS/Linux | Unbalanced quote typed | Press **Ctrl+C** |
| Homebrew installer says *"only supported on Apple Silicon"* | You are on an Intel Mac | Skip Homebrew and use Miniforge (section 2) |
| `externally-managed-environment` | Installing into system Python on Ubuntu 24.04 | Use the conda env or a venv |
| `iricore` fails to build | No Fortran compiler or environment not active | Activate `tether` (conda `gfortran`) or install `gfortran` via `apt`; on Windows use WSL2 |
| `netCDF4` fails to build | Missing HDF5/netCDF libraries | `conda install -c conda-forge hdf5 libnetcdf` or `apt install libhdf5-dev libnetcdf-dev` |
| Qt error: *could not load the Qt platform plugin xcb* | Missing X11/xcb libraries on Linux | Re-run the `libxcb-*` install in 4.1 |
| `vispy` black window or GL errors | No working OpenGL | Linux: `sudo apt install mesa-utils`, check `glxinfo | head`; in a VM, enable 3D acceleration |
| `PyQt5` will not install (Apple Silicon) | No matching wheel | `conda install -c conda-forge pyqt=5`, then rerun the pip install |
| GUI windows do not appear in WSL2 | WSLg unavailable or outdated | Update Windows and run `wsl --update`; or save figures to files |

---

## 9. Platform summary

| Platform | Recommended route | Fortran compiler | GUI (Qt / vispy) |
|---|---|---|---|
| macOS Intel | Miniforge (x86_64) | conda `gfortran` | Native, works |
| macOS Apple Silicon | Miniforge (arm64) | conda `gfortran` | Native, works |
| Windows 11 | Miniforge native, or WSL2 if compiling is needed | In WSL2: `apt`/conda | Native, or WSLg |
| Windows 10 | Miniforge native, or WSL2 if compiling is needed | In WSL2: `apt`/conda | Native, or WSLg on recent builds |
| Ubuntu (22.04 / 24.04) | Miniforge, or venv + `apt` | `apt` or conda | Native, works |

---

## 10. Known limitations of this guide

- It was written without access to the repository's source files, so any extra data files or an entry-point script not listed in `requirements_noversions.txt` are not covered. Check the repository README for those.
- Native Windows installation of `iricore` depends on whether a prebuilt wheel exists for your Python version. If `pip` has to compile it and fails, use WSL2.
