# Environment Setup

This guide recreates the Python environment for the tether current simulations (IRI ionosphere models, plotting and 3D visualisation) on **macOS (Intel and Apple Silicon)**, **Windows 10 / 11 (via WSL2)**, and **Linux (Ubuntu)**.

The approach is the same everywhere: **Miniforge (conda-forge) + one environment named `tether` + `pip install -r requirements_noversions.txt`**. On Windows this runs inside WSL2 (Ubuntu), because `iricore` needs a Linux build environment. Using the same Python version and the same tool on every machine is what keeps results consistent across computers.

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

**Windows users:** `iricore` does not compile on native Windows. Install WSL2 first (section 3), then run this quick start inside the Ubuntu terminal.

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

## 3. Windows 10 and Windows 11 (WSL2 only)

> **`iricore` does not compile on native Windows.** It needs a Linux-style Fortran build, and installing the requirements natively with Miniforge or plain Python fails at that package. On Windows, the supported route is **WSL2**: a real Ubuntu environment running inside Windows. Everything is then done in Ubuntu, using the Linux instructions in section 4.

Windows 10 reached end of support in October 2025. It still works for this project, but keep Windows updated as far as you can, since WSL2 and its graphics support depend on recent updates.

### 3.1 Requirements

- **Windows 11**, or **Windows 10 version 2004 or later (build 19041+)**. Check with `winver`.
- Virtualization enabled in the BIOS/UEFI (usually on by default on modern PCs). Check in Task Manager > Performance > CPU > "Virtualization: Enabled".
- An administrator account.

### 3.2 Install WSL2 with Ubuntu 24.04

Open **PowerShell as Administrator** (right-click Start > *Windows PowerShell (Admin)* or *Terminal (Admin)*) and run:

```powershell
wsl --install -d Ubuntu-24.04
```

Then:
1. **Reboot** if Windows asks you to.
2. Open **Ubuntu 24.04** from the Start menu. The first launch takes a few minutes.
3. Create a Linux **username and password** when prompted. (The password does not show as you type. This is normal.)

Confirm it is running as WSL version 2 (in PowerShell):

```powershell
wsl --list --verbose
```

The `VERSION` column should say `2`. If it says `1`, run `wsl --set-default-version 2` and then `wsl --set-version Ubuntu-24.04 2`.

### 3.3 Update WSL and Ubuntu

In PowerShell:

```powershell
wsl --update
```

Then, inside the **Ubuntu terminal**:

```bash
sudo apt update && sudo apt full-upgrade -y
```

### 3.4 Follow the Linux instructions inside Ubuntu

From here on, **use the Ubuntu terminal, not PowerShell or Miniforge Prompt**. Complete these in order:

1. **Section 4.1**: install the `apt` system packages (compilers, `gfortran`, Qt/OpenGL libraries).
2. **Section 4.2**: install Miniforge (Linux version).
3. **Section 4.3**: create the `tether` environment, clone the project and install the requirements.
4. **Section 5**: verify the installation.

Do **not** install Miniforge for Windows. It is not needed.

### 3.5 Keep the project inside the Linux filesystem

Clone into `~/projects` (inside Ubuntu), **not** under `/mnt/c/...`. It is much faster and avoids permission and line-ending problems.

To open your project files from Windows File Explorer, type this in the address bar:

```
\\wsl$\Ubuntu-24.04\home\<your-linux-username>\projects
```

### 3.6 Use VS Code with WSL (optional but recommended)

1. Install VS Code on Windows and add the **WSL** extension.
2. In the Ubuntu terminal, from the project folder, run `code .`
3. VS Code opens on Windows but runs everything inside Ubuntu. Pick the `tether` interpreter with *Python: Select Interpreter*.

### 3.7 GUI windows (Qt / vispy plots)

- **Windows 11:** GUI windows work automatically through WSLg.
- **Windows 10:** WSLg requires a recent Windows 10 build with WSL fully updated (`wsl --update`). If windows do not appear, update Windows, or save figures to files instead of showing them on screen (`plt.savefig("out.png")`).

Quick GUI test inside Ubuntu:

```bash
sudo apt install -y x11-apps
xeyes
```

A small window with eyes should appear. If it does, Qt and vispy windows will too.

### 3.8 Everyday use on Windows

1. Open **Ubuntu 24.04** from the Start menu (or Windows Terminal > Ubuntu).
2. Run:

```bash
conda activate tether
cd ~/projects/tether-current-simulations-austronauts
python <script_name>.py
```

### 3.9 WSL2 troubleshooting

| Symptom | Fix |
|---|---|
| `wsl --install` just prints help text | Your Windows is too old. Update Windows (needs 2004 / build 19041 or later) |
| "Virtualization is not enabled" / error `0x80370102` | Enable virtualization (Intel VT-x / AMD-V / SVM) in BIOS/UEFI, and make sure *Virtual Machine Platform* is enabled in *Turn Windows features on or off* |
| Ubuntu opens and closes immediately | Run `wsl --update` and `wsl --shutdown` in PowerShell, then reopen |
| `VERSION` shows `1` | `wsl --set-version Ubuntu-24.04 2` |
| Very slow file access | Move the project out of `/mnt/c/...` into `~/projects` |
| Out of memory during `pip install` | Create `%USERPROFILE%\.wslconfig` with `[wsl2]` and `memory=6GB`, then run `wsl --shutdown` |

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

GUI check (a plot window should open):

```bash
python -c "import matplotlib; matplotlib.use('Qt5Agg'); import matplotlib.pyplot as plt; plt.plot([1,2,3]); plt.show()"
```

---

## 6. Everyday use

Each time you open a new terminal (on Windows, this means the **Ubuntu** terminal):

```bash
conda activate tether
cd ~/projects/tether-current-simulations-austronauts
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
| `conda: command not found` | Terminal not restarted after install | Fully quit and reopen the terminal. On Windows, make sure you are in the **Ubuntu (WSL2)** terminal, not PowerShell |
| `quote>` prompt on macOS/Linux | Unbalanced quote typed | Press **Ctrl+C** |
| Homebrew installer says *"only supported on Apple Silicon"* | You are on an Intel Mac | Skip Homebrew and use Miniforge (section 2) |
| `externally-managed-environment` | Installing into system Python on Ubuntu 24.04 | Use the conda env or a venv |
| `iricore` fails to build | No Fortran compiler, environment not active, or you are on native Windows | Activate `tether` (conda `gfortran`) or install `gfortran` via `apt`. On Windows, `iricore` only builds inside WSL2 |
| `netCDF4` fails to build | Missing HDF5/netCDF libraries | `conda install -c conda-forge hdf5 libnetcdf` or `apt install libhdf5-dev libnetcdf-dev` |
| Qt error: *could not load the Qt platform plugin xcb* | Missing X11/xcb libraries on Linux | Re-run the `libxcb-*` install in 4.1 |
| `vispy` black window or GL errors | No working OpenGL | Linux: `sudo apt install mesa-utils`, check `glxinfo | head`; in a VM, enable 3D acceleration |
| `PyQt5` will not install (Apple Silicon) | No matching wheel | `conda install -c conda-forge pyqt=5`, then rerun the pip install |
| GUI windows do not appear in WSL2 | WSLg unavailable or outdated | Update Windows and run `wsl --update`; or save figures to files |

---

## 9. Platform summary

| Platform | Route | Fortran compiler | GUI (Qt / vispy) |
|---|---|---|---|
| macOS Intel | Miniforge (x86_64), native | conda `gfortran` | Native, works |
| macOS Apple Silicon | Miniforge (arm64), native | conda `gfortran` | Native, works |
| Windows 11 | **WSL2 (Ubuntu 24.04)** + Linux steps | `apt` / conda inside WSL2 | WSLg, works |
| Windows 10 | **WSL2 (Ubuntu 24.04)** + Linux steps | `apt` / conda inside WSL2 | WSLg on recent builds, otherwise save figures to files |
| Ubuntu (22.04 / 24.04) | Miniforge, or venv + `apt` | `apt` or conda | Native, works |

Native Windows (Miniforge or python.org) is **not supported**, because `iricore` does not compile there.

---

## 10. Known limitations of this guide

- It was written without access to the repository's source files, so any extra data files or an entry-point script not listed in `requirements_noversions.txt` are not covered. Check the repository README for those.
- Native Windows installation is intentionally not documented: `iricore` fails to compile there, so Windows 10 and 11 both use WSL2.
