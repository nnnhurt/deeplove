from __future__ import annotations

import logging

from django.contrib import messages
from django.contrib.auth import login, logout
from django.contrib.auth.decorators import login_required
from django.shortcuts import redirect, render

from .forms import EEGUploadForm, RegistrationForm
from .models import FileRecord
from .services.converter_client import ConverterClient

logger = logging.getLogger(__name__)


def home(request):
    if request.user.is_authenticated:
        return redirect("eeg_upload")
    return render(request, "app/landing.html")


def logout_view(request):
    logout(request)
    messages.info(request, "Вы вышли из системы.")
    return redirect("home")


def register(request):
    if request.user.is_authenticated:
        return redirect("eeg_upload")
    if request.method == "POST":
        form = RegistrationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, "Регистрация прошла успешно.")
            return redirect("eeg_upload")
    else:
        form = RegistrationForm()
    return render(request, "app/register.html", {"form": form})


@login_required
def eeg_upload(request):
    if request.method == "POST":
        form = EEGUploadForm(request.POST, request.FILES)
        if form.is_valid():
            f = form.cleaned_data["file"]
            description = form.cleaned_data.get("description") or ""
            record = FileRecord.objects.create(
                user=request.user,
                file=f,
                description=description,
                status=FileRecord.Status.PENDING,
            )
            try:
                ConverterClient().convert_async(record.id)
                messages.success(
                    request,
                    "Файл принят в обработку. Статус можно отслеживать в списке ниже.",
                )
            except Exception as e:
                logger.exception("Не удалось запустить конвертацию")
                messages.warning(
                    request,
                    f"Файл сохранён, но конвертация не запущена: {e}",
                )
            return redirect("eeg_upload")
    else:
        form = EEGUploadForm()

    records = FileRecord.objects.filter(user=request.user)[:100]
    return render(
        request,
        "app/eeg_upload.html",
        {"form": form, "records": records},
    )
