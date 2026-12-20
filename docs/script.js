// text typing animation

document.addEventListener("DOMContentLoaded", () => {
  const elements = document.querySelectorAll(".typewriter");

  elements.forEach((el) => {
    // Grab the clean text and clear the paragraph before starting
    const fullText = el.textContent.replace(/\s+/g, " ").trim();
    el.textContent = "";
    el.classList.add("typing");

    let index = 0;
    const speed = 40; // Milliseconds per character (lower = faster)

    const timer = setInterval(() => {
      el.textContent += fullText.charAt(index);
      index++;

      if (index >= fullText.length) {
        clearInterval(timer);
        // Remove cursor 1.5s after finishing (delete the next 3 lines to keep it blinking)
        setTimeout(() => {
          el.classList.remove("typing");
        }, 1500);
      }
    }, speed);
  });
});

document.addEventListener("DOMContentLoaded", () => {
  const elements = document.querySelectorAll(".equation-box");

  elements.forEach((el) => {
    // Grab the clean text and clear the paragraph before starting
    const fullText = el.textContent.replace(/\s+/g, " ").trim();
    el.textContent = "";
    el.classList.add("typing");

    let index = 0;
    const speed = 70; // Milliseconds per character (lower = faster)

    const timer = setInterval(() => {
      el.textContent += fullText.charAt(index);
      index++;

      if (index >= fullText.length) {
        clearInterval(timer);
        // Remove cursor 1.5s after finishing
        setTimeout(() => {
          el.classList.remove("typing");
        }, 1500);
      }
    }, speed);
  });
});

const cursor = document.getElementById('astro-cursor');
let mouseX = 0, mouseY = 0;
let ringX = 0, ringY = 0;

document.addEventListener('mousemove', (e) => {
  mouseX = e.clientX;
  mouseY = e.clientY;
});

// Smooth inertial lag (gives the ring "mass")
function animateCursor() {
  ringX += (mouseX - ringX) * 0.2;
  ringY += (mouseY - ringY) * 0.2;
  cursor.style.left = `${ringX}px`;
  cursor.style.top = `${ringY}px`;
  requestAnimationFrame(animateCursor);
}
animateCursor();

// React to interactive elements
document.querySelectorAll('a, button, .interactive').forEach((el) => {
  el.addEventListener('mouseenter', () => cursor.classList.add('hovering'));
  el.addEventListener('mouseleave', () => cursor.classList.remove('hovering'));
});


