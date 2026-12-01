Subscription fraud pattern: new account (30 days or less) ordering high-value financed handsets, often with a placeholder or free-domain email, missing IMEI, shipping postal code in a different province than billing, and sold through a dealer or online channel with a high historical fraud rate.
---
Account takeover (ATO) pattern: established account with a recent account update (contact number, email or address change) shortly before an upgrade or renewal order, shipped to a new address, often ordered late at night.
---
Device and identity linkage: the same email, IMEI, shipping address, contact number or driver licence appearing across multiple BANs, especially where any linked order is already labelled fraud, strongly indicates an organised ring.
---
Dealer risk: a dealer or channel whose confirmed-fraud share is well above the portfolio average, combined with new accounts and high-value devices, raises suspicion of insider or complicit-dealer activity.
---
False-positive pattern: long-tenure account, billing and shipping addresses match, order channel consistent with history, business or corporate account with an internal or corporate email, and no links to fraud-labelled orders.
---
Labelling caveat: fraud labels (sub_frd, ato_frd, frd_date) lag behind order date, so recent linked orders without a label are not evidence of legitimacy.
---
Recommended actions for true positives: hold or cancel shipment, call back on the contact number already on file (not the one on the order), request ID verification, add device IMEI and identifiers to the watch list, and escalate linked BANs for review.
---
Recommended actions for likely false positives: release the order, record the alarm as a false positive with the reason so it can feed model retraining and threshold tuning.
