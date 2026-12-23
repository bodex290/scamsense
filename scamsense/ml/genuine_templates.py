"""Hand-specified genuine service and family messages (AI-written with Claude, not real messages).

Why: public "genuine" SMS corpora are personal chat from before 2015. Without modern bank, delivery and
appointment texts a model learns "sounds like a bank = scam". TRAIN and TEST wordings are different templates.
TEST is a synthetic development check, always reported separately from real data. It was looked at while improving
TRAIN, so it is NOT an unbiased final test: that needs real messages (see ml/data/real_service_TEMPLATE.csv).
"""
import random

TRAIN = """
{bank}: Your one-time passcode is {code}. Never share this code with anyone, including us.
{bank}: {code} is your code to approve a payment of {amt} to {shop}. Don't share it. If this wasn't you, call the number on your card.
{bank}: Your statement is ready to view in the app.
{bank}: You've been paid {amt}. Your balance is {amt}.
{bank}: Your arranged overdraft was used {day}. To avoid charges pay in before 11.45pm.
{bank}: Did you just try to spend {amt} at {shop}? Reply Y for yes or N for no.
{bank}: Your new card is on its way and should arrive within 5 working days.
{bank}: A new payee was added in your app {day}. If this was you there is nothing to do.
{bank}: We'll never ask you to move money to keep it safe. Hang up and call 159 if in doubt.
{courier}: Your parcel from {shop} will be delivered {day} between {time} and {time}. Track it at {url}
{courier}: Your parcel was delivered at {time} and left with a neighbour.
{courier}: We've got your parcel. Choose a different day in our app or at {url}
{courier}: Sorry we missed you. Your parcel is at {place} post office. Bring ID to collect it.
Your {shop} order is ready to collect from {place}. Please bring your order number.
Your {shop} order has been dispatched. View it at {url}
Thanks for shopping with {shop}. How did we do? Tell us at {url}
Reminder: your appointment with Dr {name} is on {day} at {time}. Reply CANCEL if you can't attend.
NHS: You're invited to book your flu jab. Book on the NHS App or call your GP surgery.
{place} Dental: it's time for your check-up. Call us to book.
Your prescription is ready to collect from {place} Pharmacy.
{name}, your hospital appointment letter is available on the NHS App.
{place} Primary School: school closes at {time} {day} because of the weather. Please collect promptly.
{place} Council: your bins will be collected {day} because of the bank holiday.
HMRC: we've received your tax return. You don't need to do anything else.
DVLA: your vehicle tax payment was received. Thank you.
Your bill of {amt} is ready. We'll take payment by Direct Debit on {day}. View it in the app.
You've used 80% of your data. It renews on {day}.
Your train to {place} at {time} is delayed by 14 minutes.
Your taxi is outside. Driver: {name}, silver Prius.
Your table at {place} for 4 is confirmed for {day} at {time}. Reply C to cancel.
{name} here from {place} Lettings, are you free {day} at {time} for the viewing?
Hi {name}, your MOT is due soon. Call the garage to book in.
Mum can you send me {amt} for the train please? I'll pay you back {day} x
Hi Dad, my phone's nearly dead, I'll ring you when I'm home
Hey it's {name}, got a new phone but same number, sorry I missed your call
Can you transfer your half of the rent today please, same account as usual
Thanks for paying me back! Got the {amt}
{name} your share of dinner was {amt}, no rush x
Hi love, can you pick up milk on the way home?
I've sent {amt} for the gift, let me know what you get her
Urgent! Can someone cover my shift {day}? Boss is asking
Don't tell {name} about the surprise party on {day}!
Are you still coming {day}? Need to give numbers to {place} by tonight
Running late, order me a pint, I'll get the next round
Hi {name}, invoice attached to the email I sent {day}. Thanks for the work
Football {day} at {time}, {amt} each, bring cash
Your library books are due back {day}. Renew at {url}
Your gym payment of {amt} didn't go through. Please speak to reception on your next visit.
Your verification code is {code}. It expires in 10 minutes.
Use {code} to sign in to your account. If you didn't request this you can ignore it.
{bank}: thanks for calling us {day}. Rate your call from 1 to 5 by replying to this text.
{bank}: your savings rate is changing to 3.9%. The new rate is in your app messages.
{bank}: you've switched on spending notifications.
{bank}: your cheque for {amt} has cleared.
{bank}: we've cancelled your standing order to {name} as you asked.
{bank}: your mortgage adviser {name} will ring you {day} at {time}.
{bank}: your loan repayment of {amt} was collected {day}. Thank you.
{bank}: your PIN reminder has been posted. We don't send PINs by text.
You sent {amt} to {name} {day}. Reference: birthday.
Payment received: {amt} from {name}.
{courier}: we have your parcel and it's at our {place} depot. No action needed.
{courier}: your parcel was handed to {name} at {time}.
{courier}: there's a delay with your parcel from {shop}. We now expect it {day}.
{courier}: your collection is booked for {day}. Please have the parcel ready by {time}.
{shop}: your item is back in stock.
{shop}: sorry, one item in your order is out of stock and hasn't been charged.
{shop}: your sofa is being delivered {day}, our team will ring 30 minutes before.
{shop}: your click and collect parcel goes back to the warehouse {day} if it's not picked up.
{shop} sale starts {day}. Text STOP to end marketing messages.
Your warranty claim with {shop} was approved. A courier will bring the replacement {day}.
{place} Hospital: your scan is on {day} at {time}. Please don't eat for 6 hours before.
{place} Hospital: your appointment has moved to {day} at {time}. Call us if that doesn't work.
GP message: your repeat prescription was sent to {place} Pharmacy.
You're due a blood pressure check. Call {place} Medical Centre to book one.
Your dentist {name} is off sick, we need to move your appointment. Please ring the practice.
Vaccination reminder for {name}: please call the surgery when convenient.
{place} Nursery: photos day is {day}. Please return the consent form.
School lunch account is low for {name}. Top up on the parent app.
{name} was absent this morning. Please contact the school office.
{place} Council: your parking permit has been renewed.
{place} Council: garden waste collections restart {day}.
{place} Library: the book you reserved is ready to pick up.
{place} Council tax: your payment of {amt} was received, thank you.
GOV.UK: your passport application has been received.
HMRC: your new tax code will be on your next payslip.
DVLA: your new driving licence has been posted.
Jury service reminder: please arrive at {place} court at {time}.
Water supply update: repairs in {place} are finished. Thanks for your patience.
Your energy smart meter was read {day}. Your next bill is about {amt}.
Gas safety visit: our engineer {name} will arrive {day} between {time} and {time}. They carry ID.
Your internet is back up after today's fault in {place}. Sorry for the trouble.
You have a new voicemail. Dial 121 to listen.
You're roaming. Calls and texts are included in your plan while you're away.
Your plan renews {day} at {amt}. Nothing to do.
Your bus pass is ready to collect from {place} station.
Flight update: gate changes to B14. Boarding starts {time}.
Hotel {place}: your room is ready from {time}. Reception is open all night.
Your car hire is booked from {day} {time} at {place}. Bring your licence.
Your car is ready to pick up, the total is {amt}. We close at {time}. {place} Garage
Cinema booking confirmed, {day} {time}, screen 4. Show this text on the door.
Your interview at {place} is {day} at {time}. Ask for {name} at reception.
Your timesheet for this week is due by {time} {day}. HR
{place} Gym: classes are cancelled {day}.
{place} Vets: Biscuit's booster is due this month. Give us a call.
Your landlord has booked an inspection for {day} at {time}.
Your estate agent {name} here, the seller accepted your offer! Call me when you can
{name}: I've transferred {amt} for the tickets, tell me when it shows up
Did you get my bank transfer? Sent {amt} last night
What's your sort code and account number again? I owe you for lunch
Please pay {name} {amt} for the football kit when you get a sec
I lost my charger so my phone might die, back about {time}
Got a new phone for my birthday! Still the same number x
Can you ring me asap please, nothing bad
Need your answer {day} about the holiday or we lose the price
""".strip().splitlines()

TEST = """
Your security code for {bank} online banking: {code}. We will never phone you to ask for it.
{bank} alert: your balance has dropped below {amt}. Manage alerts in the app.
{bank}: your Direct Debit to Thames Water for {amt} is due {day}.
Card ending 0412 was used at {shop} for {amt} on {day}. Not you? Use the app to freeze your card.
{bank}: we're closing our {place} branch in June. See other ways to bank with us at {url}
Hello from {bank}. The change of address you asked for has been made.
{courier}: driver {name} is 6 stops away. Your slot is {time} to {time}.
{courier}: your return to {shop} has been received, refunds usually take 3 to 5 days.
We tried to deliver at {time} but nobody was in. We'll try again {day}, no need to do anything. {courier}
Your {shop} refund of {amt} has been processed to your original payment method.
Click and collect: order ready at {shop} {place}. We'll hold it for 7 days.
{place} Surgery: your blood test results are back and are normal. No action is needed.
{place} Surgery: please ring us between {time} and {time} to arrange your asthma review.
You have an eye test booked for {day}, {time}, at {place} Opticians. Call to change it.
Parents evening is {day}. Book your slots on the school app. {place} Academy
Reminder from HMRC: the Self Assessment deadline is 31 January. Search GOV.UK for help.
{place} Council: thanks for registering to vote. You'll get a poll card by post.
Roadworks on your street {day}. Please move your car before {time}. {place} Highways
Electricity will be off {day} from {time} for planned work in your area. Call 105 for help.
Your broadband engineer visits {day} between {time} and {time}. Someone over 18 must be home.
Contract update: your monthly price changes to {amt} from March. Details at {url}
Your e-ticket for {place} is in the app. Gates open at {time}.
Check-in is open for your flight to {place}. Use the airline app.
Hi, it's {name} the plumber, I can come {day} about {time} if that still suits
{name}: I've put {amt} in your account for the shopping, thank you so much
Mum I've cracked my screen again, can we go to the shop on {day}?
New number for Gran's care home is on the fridge, she'd love a call
Could you lend me {amt} till payday? Totally fine if not, ask me tonight when you see me
Quick one, did you pay the deposit for the {place} cottage yet?
We've raised {amt} for the hospice so far, thank you everyone
Please can you get back to me today, the solicitor needs our answer by {time}
Keep this quiet for now but {name} got the job!!
You owe me {amt} for the taxi haha, buy me lunch
Don't forget to claim your expenses before Friday, finance close the month at {time}
Hiya, are you selling the bike still? Would {amt} do it?
Your code for the parcel locker is {code}. Open until {time}.
{shop}: 20% off this weekend in store and online. Reply STOP to opt out
Your parking session in {place} ends at {time}. Extend it in the app.
Payslip for this month is now on the staff portal
Congratulations {name}! You passed your theory test. Bring your certificate to your practical.
""".strip().splitlines()

POOL = dict(
    bank=["Barclays", "Lloyds", "HSBC", "NatWest", "Santander", "Monzo", "Nationwide", "Halifax", "Starling"],
    courier=["Royal Mail", "DPD", "Evri", "UPS", "Yodel", "Parcelforce"],
    shop=["Argos", "John Lewis", "Next", "Boots", "Tesco", "Currys", "Amazon", "IKEA"],
    place=["Leeds", "Hackney", "Bristol", "Croydon", "Cardiff", "Stratford", "York", "Luton"],
    name=["Alex", "Priya", "Tom", "Amina", "Chris", "Zainab", "Ellie", "Marcus"],
    day=["today", "tomorrow", "Monday", "Tuesday", "Friday", "Saturday", "12/03", "4 May"],
    time=["9am", "10:30", "12.15", "2pm", "15:45", "6pm"],
    amt=["£5", "£12.50", "£20", "£45.99", "£100", "£250.00", "£600"],
    url=["https://example.com/a1", "www.example.org/track", "example.com"],
)


def fill(t, rng):
    while "{" in t:
        a = t.index("{"); b = t.index("}"); k = t[a + 1:b]
        t = t[:a] + (str(rng.randint(100000, 999999)) if k == "code" else rng.choice(POOL[k])) + t[b + 1:]
    return t


def train_messages(per=20, seed=1):
    """(message, held_out). Every sixth template goes to validation as a whole, so wording never crosses the split."""
    r = random.Random(seed); return [(fill(t, r), i % 6 == 5) for i, t in enumerate(TRAIN) for _ in range(per)]


def test_messages(seed=2):
    r = random.Random(seed); return [fill(t, r) for t in TEST]
