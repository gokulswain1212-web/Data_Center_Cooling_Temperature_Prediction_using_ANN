const form = document.getElementById("signin-form");
const errorMessage = document.getElementById("signin-error");
const button = document.getElementById("signin-button");
const passwordInput = document.getElementById("password");
const passwordToggle = document.getElementById("password-toggle");

passwordToggle.addEventListener("click", () => {
  const showing = passwordInput.type === "text";
  passwordInput.type = showing ? "password" : "text";
  passwordToggle.setAttribute("aria-pressed", String(!showing));
  passwordToggle.setAttribute("aria-label", showing ? "Show password" : "Hide password");
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  errorMessage.hidden = true;
  button.disabled = true;
  button.textContent = "Signing in…";

  try {
    const response = await fetch("/api/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "same-origin",
      body: JSON.stringify({
        username: form.elements.username.value,
        password: form.elements.password.value,
      }),
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "Sign-in failed.");
    }
    window.location.assign("/");
  } catch (error) {
    errorMessage.textContent = error.message || "Could not connect to the sign-in service.";
    errorMessage.hidden = false;
    button.disabled = false;
    button.textContent = "Sign in";
  }
});
