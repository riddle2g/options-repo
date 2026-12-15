# Swing Options Scanner (Mobile-First + Nord N30 Android APK)

## 1. Deploy the Scanner (Free on Streamlit Community Cloud)
1. Upload all files in this folder to a new GitHub repository.
2. Go to https://share.streamlit.io -> **Create app** -> pick your repo -> Main file: `app.py` -> **Deploy**.
3. Copy your live URL (e.g. `https://your-app.streamlit.app`).

## 2. Build & Install the Real Android App (.apk) on Your Nord N30
1. Open your GitHub repo -> **Actions** tab -> **Build Nord N30 Android APK**.
2. Tap **Run workflow**, paste your Streamlit URL, and tap **Run workflow**.
3. Wait ~2 minutes, open the finished run, download **SwingScanner-NordN30-APK**, unzip, and tap `app-debug.apk` on your Nord N30 to install.

## 3. Enable Instant Phone Push Notifications (Free via ntfy.sh)
1. Install the free **ntfy** app on your Nord N30 (Google Play or F-Droid).
2. Subscribe to a private topic name (e.g. `my-swing-alerts-9482`).
3. Enter that same topic name in:
   - The app's **Improve & Alerts** tab (for live manual scans), AND
   - GitHub Repo **Settings -> Secrets and variables -> Actions -> New repository secret** named `NTFY_TOPIC` (so GitHub Actions scans every 30 min during market hours, pushes BUY alerts + signal sources to your phone even when the app is closed, logs signals to `signal_log.csv`, and auto-tunes `weights.json` as outcomes resolve).
