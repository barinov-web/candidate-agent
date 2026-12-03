# Deploy on a fresh Ubuntu 24.04 VM (1 GB RAM)

You need: a VM with a public IP, a DNS `A` record for your host name (for example `agent.example.com`),
and a Groq API key (free tier).

## 1. Swap and firewall

```bash
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

sudo ufw allow 22/tcp && sudo ufw allow 80/tcp && sudo ufw allow 443/tcp
sudo ufw --force enable
```

## 2. Docker and nginx

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER   # log out and back in afterwards
sudo apt-get update && sudo apt-get install -y nginx certbot
sudo systemctl disable --now nginx   # keep it stopped until the certificate exists
```

## 3. Get the code and configure

```bash
git clone https://github.com/YOUR_USER/candidate-agent.git && cd candidate-agent
cp .env.example .env
nano .env        # set GROQ_API_KEY, ADMIN_KEY (long random string), PUBLIC_BASE_URL=https://agent.example.com
cp data/profile.example.md data/profile.md
nano data/profile.md   # the real fact card: the assistant answers ONLY from this file
sudo chown -R 1000:1000 data    # the container runs as uid 1000
```

Generate an admin key with `openssl rand -base64 36`.

## 4. Start the app

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:8000/healthz     # {"ok":true}
```

## 5. HTTPS with nginx

```bash
sudo certbot certonly --standalone -d agent.example.com \
  --pre-hook "systemctl stop nginx" --post-hook "systemctl start nginx"
sudo cp deploy/nginx.conf /etc/nginx/sites-available/candidate-agent
sudo sed -i 's/agent.example.com/YOUR_HOST/g' /etc/nginx/sites-available/candidate-agent
sudo ln -sf /etc/nginx/sites-available/candidate-agent /etc/nginx/sites-enabled/candidate-agent
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl enable --now nginx
curl -fsS https://YOUR_HOST/healthz
```

Certificates renew automatically (the hooks above are saved in the renewal config).

## 6. Create the first access code

```bash
docker compose exec app python -m candidate_agent.admin create-code --label "First recruiter" --claim-link
```

The command prints the code once and a single-use claim link (valid 72 hours). Send the claim link by
email: opening it does nothing until the recipient presses the button, so mail scanners cannot burn it.

Other commands: `list-codes`, `revoke CODE_ID`, `claim-link CODE_ID`, `usage`, `purge`.

## 7. Updates and backups

```bash
git pull && docker compose up -d --build
```

Back up `data/app.db` (codes and logs) and `data/profile.md` (the fact card). Logs are purged after 30 days
automatically.

## Uptime monitoring

The workflow `.github/workflows/uptime.yml` pings `/healthz` every 30 minutes. Add the repository variable
`UPTIME_URL` (for example `https://agent.example.com`); a failing run makes GitHub email the owner.
