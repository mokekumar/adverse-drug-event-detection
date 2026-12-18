# print("...................")
# print("medical report")
# print(".........")
# patient_report = input("enter patient details")
# keyword = [
#     "rash",
#     "fever",
#     "vomiting",
#     "headache",
#     "nausea",
#     "diarrhea",
#     "dizziness",
#     "bleeding",
#     "swelling",
#     "itching"
# ]
# found_symptoms = []

# for symptoms in keyword:
#     if symptoms in patient_report.lower():
#         found_symptoms.append(symptoms)

# print("\n..... detailed analysis report")

# if found_symptoms:
#     print("yes the potential adverse effects listed")
#     print("detected terms:",found_symptoms)
# else:
#     print("no potential adverse effects")
#     print("this is sample texte based report no medical evidence")




# print("medical report")

# patient_report = input("patient details").lower()
# keywords = [
#     "fever",
#     "vomits",
#     "sneezing",
#     "coughing"
# ]
# symptoms_found = []
# for symptoms in keywords:
#     if symptoms in patient_report:
#         if "no " + symptoms not in patient_report:
#             symptoms_found.append(symptoms)


# if symptoms_found:
#     print("adverse effects",symptoms_found)
# else:
#     print("no adverse")
from text_processor import clean_report, detect_symptoms
print("ai drug detection system")
print(".........................")

patient_report = input("enter patient details: ")

cleaned_report = clean_report(patient_report)
detected_symptoms = detect_symptoms(cleaned_report)

print("\n original data of patient", patient_report)
print("\n cleaned report of patient", cleaned_report)

if detected_symptoms:
    print("symptoms detected", detected_symptoms)
else:
    print("no symptoms found")