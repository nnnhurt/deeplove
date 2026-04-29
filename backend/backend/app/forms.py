from __future__ import annotations

from django import forms
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import User

from .eeg_formats import eeg_extensions_human, is_eeg_filename


class RegistrationForm(UserCreationForm):
    email = forms.EmailField(required=True, label="Email")

    class Meta:
        model = User
        fields = ("username", "email", "password1", "password2")

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        for _name, field in self.fields.items():
            if hasattr(field.widget, "attrs"):
                field.widget.attrs.setdefault("class", "input")


class EEGUploadForm(forms.Form):
    file = forms.FileField(label="Файл ЭЭГ")
    description = forms.CharField(
        required=False,
        label="Комментарий",
        widget=forms.Textarea(
            attrs={
                "rows": 3,
                "placeholder": "Необязательно",
                "class": "input",
            }
        ),
    )

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.fields["file"].widget.attrs.setdefault("class", "input")

    def clean_file(self):
        f = self.cleaned_data["file"]
        if not is_eeg_filename(f.name):
            raise forms.ValidationError(
                f"Недопустимый формат. Допустимы: {eeg_extensions_human()}."
            )
        return f
