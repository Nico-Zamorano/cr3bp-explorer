// text typing animation

const text = "This is a full paragraph that will naturally wrap onto multiple lines as it types out on the screen.";
const element = document.getElementById("paragraph");
let index = 0;

function typeWriter() {
  if (index < text.length) {
    element.textContent += text.charAt(index);
    index++;
    setTimeout(typeWriter, 50); // Speed in milliseconds
  }
}

typeWriter();
