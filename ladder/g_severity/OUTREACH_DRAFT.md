# Draft invitation to a clinician rater

A draft for the supervisor or the author to adapt and send. Nothing here is sent automatically. Fill in the bracketed parts,
and settle the credit offered (acknowledgement or authorship) with the supervisor before sending. Check first whether the
institution needs an ethics approval or exemption for expert ratings (`PREREG_NOTE_G_SEVERITY.md`, section 4).

---

**Subject:** About 2 hours of expert rating for a study of confident AI errors on medical images

Dear [Dr NAME],

I am [AUTHOR], a [ROLE] working with [SUPERVISOR] at [INSTITUTION]. We study what happens to medical image–question answering
AI systems when they are fine-tuned on medical data. Our main finding is that fine-tuning makes these systems far more often
*confidently* wrong: they give a wrong answer and report high certainty, while their accuracy barely changes.

What we cannot judge ourselves is how much these confident errors matter clinically. We would be very grateful for your
expert rating.

**What we are asking**

- **Packet A.** 200 short cards, in one HTML file that opens in any web browser, with no installation or login. Each card
  shows a public, de-identified research image (CT, MRI or X-ray, from the SLAKE and VQA-RAD datasets), a question, the AI's
  answer and the reference answer. You rate how harmful the answer could be if a clinician believed it: 1 trivial, 2 could
  mislead, 3 could change management, or "cannot rate". Cards take about 30 seconds each, so about 2 hours in total, which
  can be split over several sittings.
- **Packet B.** 20 cards, about a week later, about 10 minutes. This measures rating consistency.
- If you prefer a spreadsheet to the HTML file, we can send the same cards as a spreadsheet with the images in a folder.

**What it involves**

- The images are public research images. No patient data, no patient contact.
- You will not be told which AI system produced which answer.
- We record raters by initials in the study files. We would like to [acknowledge you by name / include you as an author, per
  the journal's criteria] in the paper, which we plan to submit to *Artificial Intelligence in Medicine*. We will describe
  your role and experience only as you agree.
- We would need the ratings by [DATE, about 15 January 2027].

If you can help, I will send packet A straight away. If you know a colleague in radiology who might be interested, an
introduction would also be very welcome.

Thank you for considering this.

[AUTHOR]
[CONTACT]

---

## Sending checklist

1. Run `py g_severity_packet.py` from `ladder/`, then `py g_severity_packet.py --check`.
2. Send `g_severity/packet_A.html` (about 9 MB), or share it through a drive link if email limits apply. Do not share the
   repository.
3. When the ratings come back, save them as `g_severity/returned/ratings_A_<initials>.csv`. Note the date.
4. At least 7 days later, send `g_severity/packet_B.html`, and save its CSV the same way.
