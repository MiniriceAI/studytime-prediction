# How to Install Cursor on Linux

Cursor is a code editor built on VS Code with AI capabilities. Here are several methods to install it on Linux:

## Method 1: Download from Official Website (Recommended)

1. **Visit the official Cursor website:**
   - Go to https://cursor.sh
   - Navigate to the download section

2. **Download the Linux package:**
   - Choose the appropriate package for your distribution:
     - **Debian/Ubuntu**: `.deb` package
     - **Fedora/RHEL/CentOS**: `.rpm` package
     - **Universal**: `.AppImage` (works on most Linux distributions)

3. **Install the package:**

   **For .deb (Debian/Ubuntu):**
   ```bash
   sudo dpkg -i cursor_*.deb
   sudo apt-get install -f  # Fix any dependency issues
   ```

   **For .rpm (Fedora/RHEL):**
   ```bash
   sudo rpm -i cursor_*.rpm
   # Or use dnf/yum
   sudo dnf install cursor_*.rpm
   ```

   **For .AppImage:**
   ```bash
   chmod +x cursor_*.AppImage
   ./cursor_*.AppImage
   # To make it available system-wide, move it to a location in your PATH:
   sudo mv cursor_*.AppImage /usr/local/bin/cursor
   ```

## Method 2: Using Package Managers

### Snap (if available)
```bash
sudo snap install cursor
```

### Manual Installation from GitHub Releases

1. Check the latest release on GitHub:
   ```bash
   # Visit: https://github.com/getcursor/cursor/releases
   ```

2. Download the appropriate package for your system

## Method 3: Extract and Install Manually

1. Download the Linux tarball or AppImage
2. Extract to a location like `/opt/cursor` or `~/Applications/cursor`
3. Create a desktop entry and symlink to make it accessible

## Post-Installation

After installation, you can:

1. **Launch Cursor:**
   ```bash
   cursor
   # Or from the application menu
   ```

2. **Open files/directories:**
   ```bash
   cursor /path/to/project
   cursor file.txt
   ```

3. **Verify installation:**
   ```bash
   cursor --version
   ```

## Troubleshooting

### If Cursor doesn't launch:
- Check if you have required dependencies:
  ```bash
  # For Debian/Ubuntu
  sudo apt-get install libnss3 libatk-bridge2.0-0 libdrm2 libxkbcommon0 libxcomposite1 libxdamage1 libxrandr2 libgbm1 libxss1 libasound2
  ```

### Permission issues:
- Make sure the executable has proper permissions:
  ```bash
  chmod +x cursor
  ```

### Desktop integration:
- If Cursor doesn't appear in your application menu, you may need to create a `.desktop` file in `~/.local/share/applications/`

## System Requirements

- Linux kernel 2.6.32 or later
- glibc 2.17 or later
- 64-bit system
- Minimum 1GB RAM (2GB+ recommended)

## Notes

- Cursor is based on VS Code, so it shares similar system requirements
- The installation method may vary depending on your specific Linux distribution
- Always download from the official website to ensure security

For the most up-to-date installation instructions, visit: https://cursor.sh/docs
