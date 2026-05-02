# Domain and DNS Management

Your domain name is your website's address on the internet. Wix makes it easy to manage your domain and DNS settings.

## Purchasing a Domain Through Wix

You can purchase a domain directly through Wix:
1. Go to your dashboard
2. Click "Domains" > "Get a New Domain"
3. Search for your desired domain name
4. Select the domain and complete the purchase
5. The domain is automatically connected to your Wix site

## Connecting an Existing Domain

If you already own a domain from another registrar:
1. Go to "Domains" > "Connect a Domain"
2. Choose "Connect a domain you already own"
3. Follow the step-by-step instructions
4. Update your DNS records at your current registrar:
   - Point your A record to Wix's IP address
   - Point your CNAME record to www.wixdns.net
5. Wait for DNS propagation (up to 48 hours)

## DNS Records Management

### A Record
Points your domain to an IP address. Wix provides specific IP addresses based on your site's region.

### CNAME Record
Creates an alias for your domain. For Wix, point www to www.wixdns.net.

### MX Records
Control email routing. If you're using Wix Email, use the MX records provided in your dashboard.

### TXT Records
Used for domain verification and email authentication (SPF, DKIM). Add these records as specified in your Wix dashboard.

## Domain Transfer

You can transfer a domain TO Wix from another registrar:
1. Unlock your domain at your current registrar
2. Get the authorization code (EPP code)
3. Go to "Domains" > "Transfer a Domain" in your Wix dashboard
4. Enter the domain and authorization code
5. Pay for the domain renewal (1 year extension)
6. Wait 5-7 days for the transfer to complete

## SSL Certificate

All Wix sites receive a free SSL certificate. Your site will automatically use HTTPS, which:
- Encrypts data between visitors and your site
- Improves search engine rankings
- Builds trust with your visitors
- Is required for accepting online payments

## Subdomains

You can create subdomains (e.g., shop.yourdomain.com) for different sections of your site. Go to "Domains" > "Subdomains" to manage them.
