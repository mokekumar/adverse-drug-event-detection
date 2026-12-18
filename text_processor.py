def clean_report(report):
    report = report.lower().strip()
    return report

def detect_symptoms(report):

    keywords = [
        "fever",
        "vomiting",
        "nausea",
        "headache",
        "dizziness",
        "rash",
        "bleeding"
    ]

    symptoms_found = []

    for symptom in keywords:
        if symptom in report:
            if "no " + symptom not in report:
                symptoms_found.append(symptom)
    return symptoms_found