# Deploy on a fresh Ubuntu 24.04 VM (1 GB RAM)

You need: a VM with a public IP, a DNS `A` record for your host name (for example `agent.example.com`)
pointing at it, and a Groq API key (free tier). Set the host name once and reuse it below:

```bash
export HOST=agent.example.com
```

## 1. Swap and firewall

The Docker build needs more than 1 GB, so create swap first.

```bash
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

sudo ufw allow OpenSSH && sudo ufw allow 80/tcp && sudo ufw allow 443/tcp
sudo ufw --force enable
```

## 2. Docker, nginx and certbot

Docker comes from Ubuntu's own packages (`docker.io` plus the Compose v2 plugin `docker-compose-v2`), so
no third-party repository or install script is needed.

```bash
sudo apt-get update
sudo apt-get install -y docker.io docker-compose-v2 nginx certbot python3-certbot-nginx git
sudo usermod -aG docker $USER   # log out and back in afterwards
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

Logging out and back in (step 2) clears shell variables, so set the host name again:

```bash
export HOST=agent.example.com
```

certbot's nginx plugin needs a plain port-80 site for your host name first; the real config replaces it
once the certificate exists.

```bash
echo "server { listen 80; listen [::]:80; server_name $HOST; }" | sudo tee /etc/nginx/sites-available/candidate-agent
sudo ln -sf /etc/nginx/sites-available/candidate-agent /etc/nginx/sites-enabled/candidate-agent
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl reload nginx

sudo certbot certonly --nginx -d $HOST --deploy-hook "systemctl reload nginx"

sudo cp deploy/nginx.conf /etc/nginx/sites-available/candidate-agent
sudo sed -i "s/agent.example.com/$HOST/g" /etc/nginx/sites-available/candidate-agent
sudo nginx -t && sudo systemctl enable nginx && sudo systemctl reload nginx
curl -fsS https://$HOST/healthz
```

Certificates renew automatically (the `certbot.timer` unit from the apt package); the deploy hook above is
saved in the renewal config and reloads nginx afterwards. Check with `sudo certbot renew --dry-run`.

## 6. Create the first access code

```bash
docker compose exec app python -m candidate_agent.admin create-code --label "First recruiter" --claim-link
```

The command prints the code once and a single-use claim link (valid 30 days, never longer than the code). Send the claim link by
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
`UPTIME_URL` (for example `https://agent.example.com`); a failing run makes GitHub email the owner. Without
the variable the workflow skips the check and succeeds.
