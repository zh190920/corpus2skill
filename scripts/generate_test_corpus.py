#!/usr/bin/env python3
"""
Generate a larger test corpus for testing hierarchical clustering depth.

Creates ~50 synthetic documents across multiple Wix-like topics,
enough to produce a 2-3 level hierarchy with the default branching ratio.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

# Topic templates with multiple documents each
TOPICS = {
    "wix-payments": [
        ("Setting Up Wix Payments", "Wix Payments is the built-in payment solution. To set up, go to Settings > Accept Payments and click Get Started under Wix Payments. Complete the application form with your business details. You need to choose an account type: Individual/Sole Proprietor or Company/LLC. Approval typically takes 1-3 business days."),
        ("Wix Payments Account Types", "When setting up Wix Payments, you choose between Individual (sole proprietor) and Company (LLC, corporation) account types. Important: You cannot change your account type directly in the dashboard. To switch from sole proprietorship to LLC, you must contact Wix Customer Care to close the current account and set up a new one."),
        ("Payment Processing Times", "Standard payment processing takes 2-5 business days. The first payment may take up to 7 days for initial verification. Subsequent payments typically arrive in 2-5 business days. Payouts are made to your linked bank account."),
        ("Accepted Payment Methods", "Wix Payments accepts credit cards (Visa, Mastercard, Amex, Discover), debit cards, Apple Pay, Google Pay, iDEAL (Netherlands), and SEPA Direct Debit (EU). You can also integrate PayPal and Stripe as additional payment providers."),
        ("Payout Schedule Configuration", "Configure your payout schedule: Daily, Weekly (choose your day), or Monthly payouts. Minimum payout is $1.00 USD. If your balance is below minimum, it rolls over. Change your schedule in Wix Payments > Settings > Payout Schedule."),
        ("Multi-Currency Support", "Enable multi-currency to accept international payments. Automatic conversion uses real-time exchange rates updated every 6 hours. You can also set manual prices per currency. Currency conversion fee is 1-2% above interbank rate for cross-currency payouts."),
        ("Handling Chargebacks", "If a customer disputes a charge, you'll receive a chargeback notification. Respond within the deadline with evidence. If the transaction had liability shift (3D Secure), the card issuer bears the cost. Maintain records of all transactions and communications."),
    ],
    "wix-stores": [
        ("Setting Up Your Online Store", "Install Wix Stores from the App Market. Follow the setup wizard to configure store settings including currency, shipping, and payment. Your store dashboard provides an overview of sales, orders, and inventory."),
        ("Adding Products", "Add products from your store dashboard by clicking Add Product. Configure name, description, price, images, and variants. Products can be physical items, digital downloads, or services. Each product can belong to multiple categories."),
        ("Product Variants and Options", "Create product variants for different sizes, colors, or materials. Each variant can have its own price, SKU, and inventory tracking. Use the Options panel to add variant choices like Size (S/M/L) or Color."),
        ("Inventory Management", "Track stock levels, set low-stock alerts, and manage product availability. Import/export inventory data using CSV files. Enable automatic stock deduction when orders are placed. Set back-in-stock notifications for customers."),
        ("Store Categories and Collections", "Organize products into categories for easier navigation. Create custom collections based on conditions (e.g., all products under $50). Categories appear in your store navigation, collections can be featured on your homepage."),
        ("Discount Codes and Promotions", "Create discount codes: percentage off, fixed amount, or free shipping. Set conditions like minimum order, specific products, or customer groups. Schedule promotions with start/end dates. Limit usage per customer."),
        ("Abandoned Cart Recovery", "Enable abandoned cart emails to recover lost sales. Configure email timing: first reminder at 1 hour, second at 24 hours. Include direct cart links. Track recovery rates in your analytics dashboard."),
    ],
    "wix-bookings": [
        ("Setting Up Wix Bookings", "Install Wix Bookings from the App Market. Create services as one-on-one appointments, group classes, or courses. Set duration, price, staff assignment, and location for each service."),
        ("Staff Scheduling", "Add staff members and set their working hours and availability. Assign them to specific services. Configure buffer time between appointments. Set minimum notice period for bookings."),
        ("Group Classes", "Create group classes with capacity limits. Set recurring schedules (weekly, bi-weekly). Manage waitlists when classes are full. Send reminders to participants automatically."),
        ("Payment Collection for Bookings", "Collect payments at booking or at service completion. Require credit card to secure booking. Set no-show fees and cancellation policies. Integrate with Wix Payments or PayPal."),
        ("Calendar Management", "View and manage your booking calendar. Set business hours and timezone. Block time for holidays and personal days. Enable clients to book in a specified advance window."),
        ("Course Programs", "Create multi-session courses with a fixed schedule. Set pricing for the full course or per session. Track attendance and completion. Issue certificates upon completion."),
    ],
    "wix-domains": [
        ("Purchasing a Domain", "Buy a domain directly through Wix: go to Domains > Get a New Domain, search for your name, select and purchase. The domain is automatically connected to your Wix site. WHOIS privacy is included free."),
        ("Connecting an Existing Domain", "Connect a domain from another registrar: update A record to Wix IP, CNAME www to www.wixdns.net. DNS propagation takes up to 48 hours. Follow step-by-step instructions in your dashboard."),
        ("DNS Records Management", "Manage A records, CNAME records, MX records, and TXT records from your Wix dashboard. A records point to Wix IPs, CNAME for www alias, MX for email routing, TXT for verification and SPF/DKIM."),
        ("Domain Transfer to Wix", "Transfer a domain to Wix: unlock at current registrar, get EPP code, initiate transfer in Wix dashboard. Transfer includes 1-year renewal. Process takes 5-7 days. Your site stays live during transfer."),
        ("SSL Certificate", "All Wix sites receive a free SSL certificate. HTTPS is enforced automatically. This encrypts data, improves SEO rankings, builds visitor trust, and is required for accepting payments."),
        ("Subdomain Management", "Create subdomains like shop.yourdomain.com for different sections. Manage subdomains from Domains > Subdomains. Point subdomains to specific pages on your site."),
    ],
    "wix-restaurants": [
        ("Restaurant Menu Setup", "Create menu categories (Starters, Mains, Desserts, Drinks). Add items with name, description, price, and dietary labels. Configure modifiers for size options and add-ons. Set item availability by time of day."),
        ("Online Ordering", "Enable online ordering for takeout and delivery. Customers browse menu, add items with modifiers, select ordering type, and pay online. You receive order notifications on your device and dashboard."),
        ("Delivery Configuration", "Set delivery radius and zones with different minimum orders. Configure delivery fees by zone. Estimate delivery times. Integrate with third-party delivery services like DoorDash Drive."),
        ("Table Reservations", "Enable online table booking. Configure table layout and capacity. Set reservation time slots. Manage availability and blackout dates. Send confirmation and reminder emails."),
        ("Kitchen Display System", "Connect a kitchen display to show incoming orders in real-time. Orders are organized by time received. Mark items as in-progress or completed. Integrate with receipt printers."),
        ("Restaurant Analytics", "Track order volume, popular items, peak hours, and revenue. Analyze customer preferences and ordering patterns. Export reports for accounting and menu optimization."),
    ],
    "wix-seo": [
        ("SEO Basics for Wix", "Configure meta tags for each page: title tag (50-60 chars), meta description (150-160 chars), and OG tags for social sharing. Edit from Page SEO icon in the editor. Wix auto-generates structured data."),
        ("URL and Heading Optimization", "Customize URL slugs in Pages & Menu > SEO Basics. Use proper heading hierarchy: one H1 per page, H2 for sections, H3 for subsections. Include keywords naturally in headings."),
        ("Image SEO", "Use descriptive file names before uploading. Add alt text to all images. Wix auto-compresses images and converts to WebP. Provide high-quality source images for best results."),
        ("Structured Data", "Wix automatically adds JSON-LD structured data: LocalBusiness, Product, Article, Event, and FAQ schemas. This helps search engines understand your content and display rich results."),
        ("Google Search Console", "Connect Google Search Console to monitor indexing status, search performance, and technical issues. Submit your XML sitemap (auto-generated by Wix). Track keyword rankings and click-through rates."),
        ("301 Redirects", "Set up 301 redirects when changing page URLs: go to SEO Tools > URL Redirect Manager. Enter old and new URLs. This preserves SEO value and prevents 404 errors."),
    ],
    "wix-marketing": [
        ("Email Campaign Creation", "Create email campaigns from Marketing & SEO > Email Marketing. Use templates or design from scratch. Add content blocks, products, and buttons. Set subject line and preview text. Schedule or send immediately."),
        ("Email Automations", "Set up automated sequences: Welcome Email (new subscriber), Abandoned Cart (1 hour + 24 hours), Post-Purchase (thank you + review request), Win-Back (30/60/90 day inactive subscribers)."),
        ("Social Media Integration", "Connect social media accounts to auto-post blog content. Display social feeds on your site. Add social sharing buttons. Track social referral traffic in analytics."),
        ("Subscriber Segmentation", "Create targeted segments based on purchase history, email engagement, site activity, and custom fields. Send personalized campaigns to each segment for higher conversion rates."),
        ("Marketing Analytics", "Track campaign performance: open rates, click-through rates, bounce rates, unsubscribe rates, and revenue attributed to campaigns. Average open rate benchmark: 20-25%."),
    ],
    "wix-legal": [
        ("Cookie Consent Setup", "Enable cookie consent banner in Settings > Privacy & Cookies. Choose banner style and configure consent categories: Essential, Analytics, Marketing, Functional. Wix auto-generates a linked cookie policy."),
        ("Privacy Policy", "Generate a privacy policy based on your site features. Covers what data you collect, how you use it, who you share it with, user rights, and data retention. Publish and link from your site footer."),
        ("GDPR Compliance", "For sites with European visitors: enable cookie consent, publish privacy policy, provide data export, honor deletion requests, and sign Wix's Data Processing Agreement in Settings > Privacy."),
        ("Terms and Conditions", "Create a Terms of Use page. Add mandatory acceptance checkbox at checkout: Store > Store Settings > Checkout > Enable Terms & Conditions. Link to your terms page. Customers must accept before purchasing."),
    ],
    "wix-velo": [
        ("Velo Development Platform", "Enable Velo in Dev Mode for full-stack JavaScript development. Write frontend code with $w() selectors and backend code in web modules. Access databases, external APIs, and scheduled jobs."),
        ("Database Collections", "Create collections in Content Manager. Define fields and data types. Set read/write permissions. Connect to page elements with datasets. Query data using wix-data API in Velo code."),
        ("Custom Forms with Velo", "Build custom forms with validation using Velo. Submit data to collections. Send email notifications on form submission. Implement multi-step forms. Add conditional logic and dynamic fields."),
        ("HTTP Functions", "Create HTTP endpoints in backend code for external API integrations. Define GET, POST, PUT, DELETE handlers. Secure endpoints with API keys stored in Secrets Manager. Return JSON responses."),
    ],
}


def generate_corpus(output_dir: Path, num_docs_per_topic: int = 0):
    """Generate a test corpus of documents."""
    output_dir.mkdir(parents=True, exist_ok=True)

    all_docs = []
    for topic, documents in TOPICS.items():
        for title, content in documents:
            doc = {
                "id": hashlib.sha256(content.encode()).hexdigest()[:12],
                "title": title,
                "contents": content,
                "topic": topic,
            }
            all_docs.append(doc)

    # Write as individual JSON files per topic
    for topic in TOPICS:
        topic_docs = [d for d in all_docs if d["topic"] == topic]
        topic_file = output_dir / f"{topic}.json"
        with open(topic_file, "w", encoding="utf-8") as f:
            json.dump(topic_docs, f, ensure_ascii=False, indent=2)
        print(f"  Wrote {len(topic_docs)} docs to {topic_file.name}")

    # Also write as a single JSONL file
    jsonl_path = output_dir / "all_documents.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for doc in all_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"  Wrote {len(all_docs)} docs to {jsonl_path.name}")

    print(f"\nTotal: {len(all_docs)} documents across {len(TOPICS)} topics")
    return all_docs


if __name__ == "__main__":
    output = Path(__file__).parent.parent / "test_corpus_large"
    print(f"Generating large test corpus in {output}...")
    generate_corpus(output)
    print("Done!")
