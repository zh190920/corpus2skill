# Wix Payments: Fraud Prevention and Security

Wix Payments includes built-in fraud prevention and security features to protect both merchants and customers.

## Fraud Detection

Wix Payments automatically monitors transactions for suspicious activity. Our fraud detection system uses machine learning algorithms to identify potentially fraudulent transactions based on:
- Transaction amount patterns
- Geographic anomalies
- Velocity checks (multiple rapid transactions)
- Device fingerprinting
- IP address analysis

## Liability Shift

When a transaction has "liability shift" status, it means the financial liability for that transaction has shifted from the merchant to the card issuer. This typically occurs when:
- The transaction was authenticated using 3D Secure
- The card issuer has verified the cardholder's identity

If a chargeback occurs on a transaction with liability shift, the card issuer (not you) bears the cost.

## Handling Declined Payments Due to Suspected Fraud

If a payment is declined due to suspected fraud:
1. You'll receive a notification in your Wix dashboard
2. The transaction will be marked as "Declined - Fraud Suspicion"
3. The customer will be informed that their payment could not be processed
4. You can review the transaction details in your payment history

Do NOT attempt to process the payment again through alternative means, as this may violate payment processing regulations.

## Suspicious Payment Alerts

When Wix Payments detects a suspicious payment that was still processed:
1. You'll receive an email alert
2. The transaction will be flagged in your dashboard
3. You can choose to refund the transaction immediately
4. Document your decision for your records

## Double Charges on Customer Statements

If a customer reports a double charge:
1. Check your payment history for duplicate transactions
2. If a duplicate exists, refund the extra charge immediately
3. If no duplicate is found, the customer may be seeing a pending authorization
4. Authorizations typically drop off within 3-5 business days
5. Advise the customer to contact their bank if the charge persists

## PCI Compliance

Wix Payments is PCI DSS Level 1 compliant, the highest level of security certification. All payment data is encrypted and transmitted securely. You do not need to handle PCI compliance yourself when using Wix Payments.
