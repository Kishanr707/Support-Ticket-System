# Deploying the app to AWS (one EC2 server)

Caddy (HTTPS) serves the React frontend and the FastAPI backend, with PostgreSQL behind it. Docker Compose runs everything.

## 0. Add the files to the repo
Put `docker-compose.prod.yml`, `Caddyfile` and `DEPLOY.md` in the repo root, then commit and push.

## 1. Protect your account
In the AWS console, turn on MFA for the root user and create a budget alert under
Billing → Budgets.

## 2. Launch the server (EC2 → Launch instance)
- Region: Asia Pacific (Mumbai), ap-south-1
- OS: Ubuntu Server 24.04 LTS (64-bit x86)
- Type: t3.small (2 GB RAM)
- Key pair: create one and keep the .pem file safe
- Storage: 20 GB gp3
- Security group inbound rules:
  - SSH 22, source "My IP"
  - HTTP 80, source Anywhere
  - HTTPS 443, source Anywhere
  - Do NOT open 8000 or 5432

Then EC2 → Elastic IPs → Allocate, and Associate it with the instance.

## 3. Connect
From your computer:

    ssh -i your-key.pem ubuntu@YOUR_IP

## 4. Install Docker and add swap (on the server)

    sudo apt update && sudo apt install -y docker.io docker-compose-v2 git
    sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
    sudo mkswap /swapfile && sudo swapon /swapfile
    echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

## 5. Get the code and create secrets

    git clone https://github.com/Kishanr707/Support-Ticket-Frontend.git
    git clone https://github.com/Kishanr707/Support-Ticket-System.git
    cd Support-Ticket-System

Set your address. Without a domain, use your IP with dashes plus `.sslip.io`
(for 13.201.5.9 that is `13-201-5-9.sslip.io`). With a domain, point an
A records for both the name and `api.` + the name at the Elastic IP.

    cat > .env <<END
    SITE_ADDRESS=13-201-5-9.sslip.io
    DB_PASSWORD=$(openssl rand -hex 24)
    JWT_SECRET=$(openssl rand -hex 32)
    API_ADDRESS=api.13-201-5-9.sslip.io
    END
    chmod 600 .env
    nano .env      # replace both example addresses with yours

## 6. Start

    sudo docker compose -f docker-compose.prod.yml up -d --build
    sudo docker compose -f docker-compose.prod.yml ps

The first build takes several minutes. Then open
`https://YOUR_API_ADDRESS/health/ready`, then `https://YOUR_ADDRESS` for the app.

## 7. Make your first admin
Register on the app's sign-up page, then:

    sudo docker compose -f docker-compose.prod.yml exec db \
      psql -U ticket_user -d tickets \
      -c "UPDATE users SET role='admin' WHERE email='you@example.com';"

## Day to day
Update after pushing new code:

    git -C ../Support-Ticket-Frontend pull && git pull && sudo docker compose -f docker-compose.prod.yml up -d --build

Logs:

    sudo docker compose -f docker-compose.prod.yml logs -f backend

Back up the database (then copy the file off the server):

    sudo docker compose -f docker-compose.prod.yml exec -T db \
      pg_dump -U ticket_user tickets > backup.sql

## Stopping costs
Terminate the instance AND release the Elastic IP. Terminating deletes the database.