# Jenkins lokal untuk CD (pengganti self-hosted runner)

**Kegunaan:** menjalankan Continuous Delivery di komputer sendiri. CI tetap di GitHub Actions (`ci.yml`),
CD dijalankan Jenkins lewat `Jenkinsfile` (deploy) dan `Jenkinsfile.monitor` (drift + retraining).
**Input yang dibutuhkan:** Windows/Linux/macOS dengan Java 17 atau 21, Python 3.11, Git, Docker Desktop (opsional), repo GitHub kelompok.
**Output yang dihasilkan:** server Jenkins di http://localhost:8180 dengan dua job: `stroke-cd` dan `stroke-monitor`.
**Signifikansi:** memenuhi ketentuan dosen (CD lokal dengan Jenkins) dan membuat seluruh pipeline dapat didemokan tanpa cloud.

## 1. Pasang Java dan jalankan Jenkins
1. Pasang JDK 17 atau 21 (mis. Temurin dari adoptium.net), centang opsi *Set JAVA_HOME*. Cek: `java -version`.
2. Unduh `jenkins.war` (jenkins.io -> Download -> LTS -> Generic Java package).
3. Jalankan DI TERMINAL AKUN ANDA SENDIRI (bukan sebagai layanan Windows, agar Jenkins memakai Python, Git, dan Docker Anda):
   `java -jar jenkins.war --httpPort=8180`
4. Buka http://localhost:8180, tempel *initial admin password* dari konsol (atau dari `%USERPROFILE%\.jenkins\secrets\initialAdminPassword`),
   pilih *Install suggested plugins* (sudah memuat Git dan Pipeline), buat akun admin.
   Alternatif sesuai tutorial DataCamp: pasang paket Windows Jenkins sebagai layanan, tetapi jalankan layanannya dengan akun pengguna Anda
   agar Docker Desktop dapat diakses.

## 2. Buat job CD
1. *New Item* -> nama `stroke-cd` -> **Pipeline** -> OK.
2. Bagian *Pipeline*: Definition = **Pipeline script from SCM**, SCM = Git, Repository URL = URL repo GitHub kelompok
   (repo privat: tambahkan Credentials), Branch = `*/main`, Script Path = `Jenkinsfile`. Save.
3. **Build with Parameters** (build pertama): isi `DVC_STORAGE_PATH` dengan path absolut folder `dvc-storage`
   (mis. `C:/Users/nama/dvc-storage`; folder yang sama dengan tujuan `dvc push` Anda), lalu Build.
4. Buka build -> *Console Output* / *Stage View* untuk melihat tiap stage. Tangkapan layar Stage View = bukti slide 3 dan 9.

## 3. Buat job monitoring (opsional tetapi disarankan)
Sama seperti di atas, nama `stroke-monitor`, Script Path = `Jenkinsfile.monitor`. Parameter `BATCH_FILE` = `data/incoming/batch_older.csv`.

## 4. Masalah umum
- `python` tidak ditemukan: isi parameter `PYTHON_BIN` dengan `py -3.11` atau path lengkap python.exe.
- `docker` tidak dikenali atau ditolak: pastikan Docker Desktop berjalan dan Jenkins dijalankan dari akun yang sama; atau centang `SKIP_DOCKER`.
- `dvc pull` gagal: path `DVC_STORAGE_PATH` salah, atau `dvc push` belum pernah dijalankan dari komputer pengembang.
- Build pertama lama (pip install + training): wajar, 5-10 menit.
- Jangan menjalankan Jenkins di dalam Docker dengan `chmod 777 docker.sock` (cara di artikel Medium); itu hanya pintasan dan berisiko.
