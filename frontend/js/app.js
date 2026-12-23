const API_URL = "http://127.0.0.1:8000/predict";

const form = document.getElementById("prediction-form");
const resultSection = document.getElementById("result");
const submitButton = form.querySelector("button[type='submit']");

console.log("JavaScript loaded successfully");

function normalizeNumber(value) {
    const persianDigits = "۰۱۲۳۴۵۶۷۸۹";
    const arabicDigits = "٠١٢٣٤٥٦٧٨٩";

    return value
        .replace(/[۰-۹]/g, digit => persianDigits.indexOf(digit))
        .replace(/[٠-٩]/g, digit => arabicDigits.indexOf(digit))
        .replace(/٫/g, ".")
        .replace(/,/g, ".");
}

form.addEventListener("submit", async function (event) {

    event.preventDefault();

    // Read form values
    const formData = new FormData(form);

    const getNumber = (name) => {
        return Number(normalizeNumber(formData.get(name)));
    };

    const patientData = {
        age: getNumber("age"),
        sex: getNumber("sex"),
        cp: getNumber("cp"),
        trestbps: getNumber("trestbps"),
        chol: getNumber("chol"),
        fbs: getNumber("fbs"),
        restecg: getNumber("restecg"),
        thalach: getNumber("thalach"),
        exang: getNumber("exang"),
        oldpeak: getNumber("oldpeak"),
        slope: getNumber("slope"),
        ca: getNumber("ca"),
        thal: getNumber("thal")
    };

    // Loading state
    submitButton.disabled = true;
    submitButton.textContent = "در حال پردازش...";

    resultSection.classList.remove("hidden", "error");
    resultSection.innerHTML = "<p>در حال ارسال اطلاعات به مدل...</p>";

    try {

        // Send request to FastAPI
        const response = await fetch(API_URL, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(patientData)
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "خطا در پردازش درخواست"
            );
        }

        // Extract prediction results
        const prediction = data.prediction;
        const class0 = data.class_0_probability * 100;
        const class1 = data.class_1_probability * 100;

        // Display result
        const statusText = prediction === 1
            ? "طبقه‌بندی مدل: کلاس دارای بیماری"
            : "طبقه‌بندی مدل: کلاس بدون بیماری";

        const statusColor = prediction === 1
            ? "#dc2626"
            : "#16a34a";

        resultSection.innerHTML = `
            <h2>نتیجه طبقه‌بندی</h2>

            <p class="status" style="color: ${statusColor}">
                ${statusText}
            </p>

            <p>احتمال سلامت: ${class0.toFixed(2)}٪</p>

            <div class="bar-container">
                <div class="bar class0" style="width: ${class0}%"></div>
            </div>

            <p>احتمال بیماری: ${class1.toFixed(2)}٪</p>

            <div class="bar-container">
                <div class="bar class1" style="width: ${class1}%"></div>
            </div>
        `;

    } catch (error) {

        resultSection.classList.add("error");

        resultSection.innerHTML = `
            <h2>خطا</h2>
            <p>${error.message}</p>
            <p>اتصال Backend را بررسی کنید.</p>
        `;

    } finally {

        submitButton.disabled = false;
        submitButton.textContent = "اجرای طبقه‌بندی";

    }

});